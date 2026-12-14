from __future__ import annotations

import ctypes
from ctypes import wintypes
from functools import partial

import numpy as np
import win32api
import win32con
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QFontMetrics, QGuiApplication, QImage, QPainter, QPen, QPicture, QPixmap, QRawFont, QTextLayout, QTextOption
from PySide6.QtWidgets import QWidget

from app.capture import Rect, exclude_window_from_capture, physical_cursor_position
from app.renderer import (
    MIN_LOGICAL_FONT_SIZE,
    OverlayPatch,
    RenderedBlock,
    SourceLayout,
    SourceRow,
    contrast_outline,
    layout_expanded_text,
    layout_horizontal_text,
)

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


def _utf16_to_codepoint_map(text: str) -> list[int]:
    """Map each UTF-16 code unit offset (0..utf16_len) to a Python str index."""
    mapping: list[int] = []
    for index, ch in enumerate(text):
        mapping.append(index)
        if ord(ch) > 0xFFFF:
            mapping.append(index)
    mapping.append(len(text))
    return mapping


def _qt_wrap_text_anywhere(font: QFont, text: str, max_width: int) -> list[str]:
    """Preserve Qt's TextWrapAnywhere (character-level) wrapping for fixed-box text."""
    option = QTextOption()
    option.setWrapMode(QTextOption.WrapMode.WrapAnywhere)
    width = max(1, max_width)
    lines: list[str] = []
    for paragraph in text.splitlines() or [text]:
        if not paragraph.strip():
            lines.append("")
            continue
        utf16_to_py = _utf16_to_codepoint_map(paragraph)
        max_offset = len(utf16_to_py) - 1
        layout = QTextLayout(paragraph, font)
        layout.setTextOption(option)
        layout.beginLayout()
        while True:
            line = layout.createLine()
            if not line.isValid():
                break
            line.setLineWidth(width)
            start_u16 = min(max(0, line.textStart()), max_offset)
            end_u16 = min(max(start_u16, line.textStart() + line.textLength()), max_offset)
            segment = paragraph[utf16_to_py[start_u16]:utf16_to_py[end_u16]].strip()
            if segment:
                lines.append(segment)
        layout.endLayout()
    return lines or [text]


class TranslationOverlayWindow(QWidget):
    """
    Transparent always-on-top overlay excluded from screen capture (WDA_EXCLUDEFROMCAPTURE)
    so continuous capture sees the original underlying window without flicker.
    """

    def __init__(self) -> None:
        super().__init__()
        self._pixmap: QPixmap | None = None
        self._folded_patch: OverlayPatch | None = None
        self._expanded = False
        self._visible_bounds = (0, 0, 0, 0)
        self._source_frame: np.ndarray | None = None
        self._text_blocks: list[RenderedBlock] = []
        self._text_font: tuple[bool, int, int] = (True, MIN_LOGICAL_FONT_SIZE, 28)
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

    def update_geometry_physical(self, rect: Rect) -> bool:
        screen, origin = _screen_for_physical_point(rect.left + rect.width // 2, rect.top + rect.height // 2)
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
            self.update()
        return layout_changed

    def set_patch(self, rect: Rect, patch: OverlayPatch | None, *, source_frame: np.ndarray | None = None) -> None:
        self._folded_patch = None
        self.update_geometry_physical(rect)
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
        if patch.rebuild is not None and patch.dpr != self._dpr:
            patch = self._folded_patch = patch.rebuild(dpr=self._dpr)
        if self._expanded and patch.truncated_indices and patch.rebuild is not None:
            height, width = patch.rgba.shape[:2]
            x1, y1, x2, y2 = (round(coord * self._dpr) for coord in self._visible_bounds)
            patch = patch.rebuild(
                dpr=self._dpr, expanded_indices=patch.truncated_indices,
                visible_bounds=(max(0, x1), max(0, y1), min(width, x2), min(height, y2)),
            )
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
        self._folded_patch = None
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

    def toggle_expansion(self) -> bool:
        if not self._expanded:
            patch = self._folded_patch
            if patch is not None:
                if not patch.truncated_indices or patch.rebuild is None:
                    return False
            else:
                # Evaluate the current folded layout even before the first paint event.
                picture = QPicture()
                painter = QPainter(picture)
                try:
                    painter.setFont(self.font())
                    self._paint_translation(painter)
                finally:
                    painter.end()
                if not any(block.truncated for block in self._text_blocks):
                    return False
        self._expanded = not self._expanded
        self._refresh_patch()
        self.update()
        return True

    def reset_expansion(self) -> None:
        if self._expanded:
            self.toggle_expansion()

    def clear_patch(self, *, reset_expansion: bool = False) -> None:
        if reset_expansion:
            self._expanded = False
        self._folded_patch = None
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
        base_font = QFont(self._custom_font) if self._custom_font is not None else QFont(painter.font())
        expanded_blocks = []
        occupied = []
        regular_text = []

        def draw_clipped(box, font, draw, background_box=None, background=None):
            painter.setFont(font)
            painter.save()
            painter.setClipRect(box)
            if background_box is not None:
                painter.fillRect(background_box, background)
            draw()
            painter.restore()

        def paint_regular(box, background_box, background, font, draw):
            if self._expanded:
                painter.fillRect(background_box.intersected(box), background)
                regular_text.append(partial(draw_clipped, box, font, draw))
            else:
                draw_clipped(box, font, draw, background_box, background)

        def draw_horizontal(lines, color, outline):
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
                          size, vertical_chars, vertical_ellipsis_only):
            def draw_text(rect, text_flags, value):
                if outline is not None:
                    painter.setPen(QColor(*outline))
                    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        painter.drawText(rect.translated(dx, dy), text_flags, value)
                painter.setPen(QColor(*color))
                painter.drawText(rect, text_flags, value)
            if vertical:
                if vertical_chars:
                    rows = max(1, box.height() // size)
                    for index, char in enumerate(vertical_chars):
                        column = index // rows
                        x = box.right() + 1 - (column + 1) * size if vertical_rtl else box.left() + column * size
                        if x < box.left() or x >= box.right() + 1:
                            break
                        y = box.top() + (index % rows) * size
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

        for block in self._text_blocks:
            block.truncated = False
            text = block.translated_text.strip()
            if self._expanded and block.preserve_source:
                occupied.append(tuple(round(value / self._dpr) for value in block.xyxy))
            if block.preserve_source or not text:
                continue
            block.full_translated_text = block.translated_text

            # Convert physical coordinates to Qt logical pixels exactly once.
            left, top, right, bottom = (round(value / self._dpr) for value in block.xyxy)
            box = QRect(left, top, max(1, right - left), max(1, bottom - top)).intersected(self.rect())
            if box.isEmpty():
                continue
            background_box = box
            align = Qt.AlignmentFlag.AlignCenter
            flags = int(align) | int(Qt.TextFlag.TextWrapAnywhere)
            if block.display_bounds is not None:
                x1, y1, x2, y2 = (round(value / self._dpr) for value in block.display_bounds)
                box = QRect(x1, y1, max(1, x2 - x1), max(1, y2 - y1)).intersected(self.rect())
                if box.isEmpty():
                    continue
                horizontal = {"left": Qt.AlignmentFlag.AlignLeft, "right": Qt.AlignmentFlag.AlignRight}.get(
                    block.horizontal_alignment, Qt.AlignmentFlag.AlignHCenter)
                flags = int(horizontal | Qt.AlignmentFlag.AlignVCenter) | int(Qt.TextFlag.TextWrapAnywhere)

            anchor = (box.left(), box.top(), box.right() + 1, box.bottom() + 1)
            red, green, blue = block.bg_rgb
            background = QColor(red, green, blue)
            luminance = 0.299 * red + 0.587 * green + 0.114 * blue
            color = block.custom_color if block.custom_color is not None else block.fg_rgb if block.preserve_color else (
                (20, 20, 20) if luminance >= 140 else (250, 250, 250))
            outline = contrast_outline(color) if block.custom_color is not None or block.preserve_color else None

            if not block.vertical and not (self._allow_font_overflow and not block.widen_horizontal):
                logical_source = _to_logical_source_layout(block.source_layout, self._dpr)
                short_edge = min(box.width(), box.height())
                fallback_start = max(MIN_LOGICAL_FONT_SIZE, min(26, round(short_edge * 0.7)))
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
                        fm = QFontMetrics(_font(sz))
                        metrics_cache[sz] = fm
                    return fm

                box_xyxy = (box.left(), box.top(), box.left() + box.width(), box.top() + box.height())
                hlayout = layout_horizontal_text(
                    text,
                    box_xyxy,
                    auto=auto,
                    min_size=minimum,
                    max_size=maximum,
                    source=logical_source,
                    widen_horizontal=block.widen_horizontal,
                    horizontal_alignment=block.horizontal_alignment,
                    fallback_start_size=fallback_start,
                    stroke_for_size=lambda _sz, st=stroke_px: st,
                    measure_ink_height=lambda sz, sample: (
                        (lambda b: b[3] - b[1])(_qt_ink_box(_metrics(sz), sample, 0))
                    ),
                    measure_advance=lambda sz, s: max(
                        _metrics(sz).horizontalAdvance(s),
                        _metrics(sz).boundingRect(s).width(),
                    ),
                    measure_line=lambda sz, s, st: _qt_ink_box(_metrics(sz), s, st),
                    wrap_text=lambda sz, s, w: _qt_wrap_text_anywhere(_font(sz), s, w),
                )
                block.truncated = hlayout.truncated
                draw_font = QFont(base_font)
                draw_font.setPixelSize(hlayout.font_size)
                if self._expanded and block.truncated:
                    painter.fillRect(background_box, background)
                    expanded_blocks.append((block, anchor, draw_font, color, outline, background))
                    continue
                occupied.append(anchor)
                paint_regular(box, background_box, background, draw_font,
                              partial(draw_horizontal, hlayout.lines, color, outline))
                continue

            font = QFont(base_font)
            short_edge = min(box.width(), box.height())
            allow_overflow_mode = self._allow_font_overflow and not block.widen_horizontal
            if allow_overflow_mode:
                size = max(6, min(26, round(short_edge * 0.7))) if auto else maximum
            else:
                size = max(MIN_LOGICAL_FONT_SIZE, min(26, round(short_edge * 0.7))) if auto else max(MIN_LOGICAL_FONT_SIZE, maximum)
            font.setPixelSize(size)
            if allow_overflow_mode:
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
            vertical_chars: list[str] = []
            vertical_ellipsis_only: tuple[int, int] | None = None
            if block.vertical:
                chars = [char for char in text if not char.isspace()]
                floor = (
                    size
                    if allow_overflow_mode
                    else MIN_LOGICAL_FONT_SIZE
                    if (block.widen_horizontal or auto)
                    else max(MIN_LOGICAL_FONT_SIZE, minimum)
                )
                size = max(size, floor)
                while size > floor and (box.width() // size) * (box.height() // size) < len(chars):
                    size -= 1
                if allow_overflow_mode:
                    rows = max(1, box.height() // size)
                    columns = (len(chars) + rows - 1) // rows
                    if columns > 1:
                        longer_rows = (len(chars) + columns - 2) // (columns - 1)
                        compact_size = box.height() // longer_rows
                        if max(floor, round(size * 0.85)) <= compact_size < size:
                            size = compact_size
                    vertical_chars = chars
                else:
                    max_rows = box.height() // size
                    max_cols = box.width() // size
                    capacity = max_rows * max_cols
                    if len(chars) <= capacity:
                        columns = (len(chars) + max_rows - 1) // max_rows if max_rows > 0 else 0
                        if columns > 1:
                            longer_rows = (len(chars) + columns - 2) // (columns - 1)
                            compact_size = box.height() // longer_rows
                            if (
                                max(floor, round(size * 0.85)) <= compact_size < size
                                and (box.width() // compact_size) * (box.height() // compact_size) >= len(chars)
                            ):
                                size = compact_size
                        vertical_chars = chars
                    else:
                        block.truncated = True
                        if capacity > 0:
                            vertical_chars = (chars[:capacity - 1] + ["…"]) if capacity > 1 else ["…"]
                        else:
                            font.setPixelSize(size)
                            stroke_px = 1 if outline is not None else 0
                            ebx1, eby1, ebx2, eby2 = _qt_ink_box(QFontMetrics(font), "…", stroke_px)
                            ew, eh = ebx2 - ebx1, eby2 - eby1
                            if ew <= box.width() and eh <= box.height():
                                ex = box.left() + (box.width() - ew) // 2 - ebx1
                                ey = box.top() + (box.height() - eh) // 2 - eby1
                                vertical_ellipsis_only = (ex, ey)
                font.setPixelSize(size)
            else:
                floor = size if allow_overflow_mode else MIN_LOGICAL_FONT_SIZE if (block.widen_horizontal or auto) else max(MIN_LOGICAL_FONT_SIZE, minimum)
                while size > floor:
                    painter.setFont(font)
                    if painter.boundingRect(box, flags, text).height() <= box.height():
                        break
                    size -= 1
                    font.setPixelSize(size)
            if self._expanded and block.truncated:
                painter.fillRect(background_box, background)
                expanded_blocks.append((block, anchor, font, color, outline, background))
                continue
            occupied.append(anchor)
            draw = partial(
                draw_box_text, box, flags, text, color, outline, block.vertical,
                block.vertical_rtl, size, vertical_chars, vertical_ellipsis_only,
            )
            paint_regular(box, background_box, background, font, draw)

        visible = self._visible_bounds
        expanded_text = []
        if visible[0] < visible[2] and visible[1] < visible[3]:
            for block, anchor, font, color, outline, background in expanded_blocks:
                metrics = QFontMetrics(font)
                stroke = int(outline is not None)
                bounds, glyphs = layout_expanded_text(
                    block, anchor, visible, occupied, font.pixelSize(),
                    lambda value: _qt_ink_box(metrics, value, stroke),
                    metrics.horizontalAdvance,
                )
                x1, y1, x2, y2 = bounds
                painter.fillRect(QRect(x1, y1, x2 - x1, y2 - y1), background)
                expanded_text.append((bounds, font, glyphs, color, outline))

        for (x1, y1, x2, y2), font, glyphs, color, outline in expanded_text:
            painter.setFont(font)
            painter.save()
            painter.setClipRect(QRect(x1, y1, x2 - x1, y2 - y1))
            for x, y, value in glyphs:
                if outline is not None:
                    painter.setPen(QColor(*outline))
                    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        painter.drawText(x1 + x + dx, y1 + y + dy, value)
                painter.setPen(QColor(*color))
                painter.drawText(x1 + x, y1 + y, value)
            painter.restore()

        # Regular text has priority when there is no space to avoid overlap.
        for draw in regular_text:
            draw()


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
