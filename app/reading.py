"""Logical-pixel reading layer shared by both folded renderers."""
from dataclasses import dataclass
from functools import lru_cache
import math
import re

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QFontMetricsF

from app.renderer import _GRAPHEME, _visible_wrap_lines, _wrap_text_verified


@dataclass
class ReadingPage:
    start: int
    end: int
    glyphs: list[tuple[int, int, str]]


@dataclass
class ReadingState:
    indices: list[int]
    position: int
    pages: list[ReadingPage]
    page: int
    offset: int
    box: QRect
    font: QFont
    padding: int
    label_height: int

    @property
    def index(self):
        return self.indices[self.position]


def _place(anchor, screen, width, height, obstacles):
    cx, cy = anchor.center().toTuple()
    x, y = cx - width // 2, cy - height // 2
    candidates = [(x, y), (x, anchor.top() - height - 8), (x, anchor.bottom() + 9),
                  (anchor.left() - width - 8, y), (anchor.right() + 9, y)]
    boxes = [QRect(max(screen.left(), min(a, screen.right() + 1 - width)),
                   max(screen.top(), min(b, screen.bottom() + 1 - height)), width, height)
             for a, b in candidates]

    def score(box):
        overlap = sum(r.width() * r.height() for other in obstacles
                      if not (r := box.intersected(other)).isEmpty())
        return overlap, (box.center().x() - cx) ** 2 + (box.center().y() - cy) ** 2

    best = min(boxes, key=score)
    return boxes[0] if score(best)[0] else best


def _lines(text, limit, measure, advance):
    # Wrapping drops separator spaces. Assign them and the original line ending
    # to the preceding source range without normalizing CRLF or blank lines.
    start = 0
    for match in re.finditer(r"[^\r\n]*(?:\r\n?|\n|$)", text):
        if match.start() == match.end():
            break
        paragraph = match[0].strip()
        if not paragraph:
            lines = [""]
        elif len(paragraph) <= 64 and measure(paragraph) <= limit:
            lines = [paragraph]
        elif len(paragraph) <= 64 and len(text) <= 160:
            lines = _wrap_text_verified(paragraph, measure, limit, advance)
        else:
            # The full paragraph optimizer explores every possible break.
            lines = list(_visible_wrap_lines(paragraph, limit, advance, measure))
        for i, line in enumerate(lines):
            end = match.end() if i == len(lines) - 1 else text.index(line, start) + len(line)
            while end < match.end() and text[end].isspace():
                end += 1
            yield start, end, line
            start = end


def _labels(tr, position, count, page, pages):
    cell = tr("{n}/{total}번째 칸").format(n=position + 1, total=count)
    number = tr("{n}/{total}쪽").format(n=page + 1, total=pages)
    if page + 1 < pages:
        action = tr("Alt+4 다음 쪽")
    elif position + 1 < count:
        action = tr("Alt+4 다음 칸")
    else:
        action = tr("Alt+4 닫기")
    return (cell + "    " + number, number), (action, "Alt+4")


def _layout(text, vertical, rtl, font, screen, tr=str, position=0, count=1):
    size = font.pixelSize()
    fm = QFontMetrics(font)
    gap = math.ceil(size / 4)
    label = QFont(font)
    label.setPixelSize(12)
    label_metrics = QFontMetrics(label)
    sw, sh = screen.width(), screen.height()

    @lru_cache(None)
    def ink(value):
        rect = fm.tightBoundingRect(value)
        return rect if not rect.isEmpty() else QRect(0, -fm.ascent(), 0, fm.height())

    units = set(_GRAPHEME.findall(text))
    visible = [ink(u) for u in units if not u.isspace()]
    cell_w = max((r.width() for r in visible), default=size)
    # A line may contain both a high accent and a low descender.
    cell_h = max((r.height() for r in visible), default=size)
    if visible and not vertical:
        combined = max(r.bottom() for r in visible) + 1 - min(r.top() for r in visible)
        cell_h = max(cell_h, min(sh, combined))
    if vertical:
        cell_w, cell_h = max(size, cell_w), max(size, cell_h)
    if sw < cell_w or sh < cell_h:
        return None
    pad = min(8, (sw - cell_w) // 2, (sh - cell_h) // 2)
    width = min(sw, max(cell_w + 2 * pad, min(480, size * 24 + 2 * pad, sw * 4 // 5)))
    height = min(sh, max(cell_h + 2 * pad, sh * 3 // 5))
    inner = width - 2 * pad
    label_h = label_metrics.height() + gap
    if inner < label_metrics.horizontalAdvance("Alt+4") or height < 2 * (label_h + pad) + 2 * cell_h:
        label_h = 0
    body = height - 2 * (pad + label_h)
    if vertical:
        limit = body // cell_h

        def measure(value):
            return len(_GRAPHEME.findall(value))

        def advance(unit):
            return 1
    else:
        limit = inner
        advance = lru_cache(None)(QFontMetricsF(font).horizontalAdvance)

        @lru_cache(None)
        def measure(value):
            width = ink(value).width()
            return max(width, fm.horizontalAdvance(value)) if len(value) > 1 else width

    pages = []
    used = maximum = longest = 0
    capacity = inner if vertical else body
    for start, end, line in _lines(text, limit, measure, advance):
        rect = ink(line)
        extent = cell_w if vertical else (rect.height() if line else min(fm.height(), capacity))
        if extent > capacity or (not vertical and rect.width() > inner):
            return None
        if not pages or used + gap + extent > capacity:
            pages.append(ReadingPage(start, end, []))
            used = 0
        if used:
            used += gap
        page = pages[-1]
        page.end = end
        top = pad + label_h
        if vertical:
            left = width - pad - used - cell_w if rtl else pad + used
            column = _GRAPHEME.findall(line)
            longest = max(longest, len(column))
            for row, unit in enumerate(column):
                r = ink(unit)
                page.glyphs.append((left + (cell_w - r.width()) // 2 - r.x(),
                                    top + row * cell_h + (cell_h - r.height()) // 2 - r.y(), unit))
        else:
            page.glyphs.append((pad - rect.x(), top + used - rect.y(), line))
        used += extent
        maximum = max(maximum, used)
    # Empty source lines consume space, but never require a keypress just to
    # pass a completely blank page on a very short screen.
    nonempty = []
    for page in pages:
        if any(value.strip() for _, _, value in page.glyphs):
            if not nonempty:
                page.start = 0
            nonempty.append(page)
        elif nonempty:
            nonempty[-1].end = page.end
    if not nonempty:
        return None
    pages = nonempty
    if vertical:
        needed = maximum
        if label_h:
            for n in range(len(pages)):
                for choices in _labels(tr, position, count, n, len(pages)):
                    needed = max(needed, label_metrics.horizontalAdvance(choices[0]))
        new_width = min(width, needed + 2 * pad)
        if rtl and new_width < width:
            for page in pages:
                page.glyphs = [(x + new_width - width, y, u) for x, y, u in page.glyphs]
        width = new_width
        height = longest * cell_h + 2 * (pad + label_h)
    else:
        height = maximum + 2 * (pad + label_h)
    return pages, width, height, pad, label_h


def open_reader(blocks, bounds, dpr, base_font, floor, index=None, offset=0,
                tr=str, previous=None):
    def logical(coords):
        x, y, r, b = (round(v / dpr) for v in coords)
        return QRect(x, y, max(1, r - x), max(1, b - y))

    x, y, r, b = bounds
    screen = QRect(x, y, r - x, b - y)
    anchors = [logical(block.xyxy).intersected(screen) for block in blocks]
    indices = previous.indices.copy() if previous else [
        i for i, block in enumerate(blocks) if block.truncated and not block.preserve_source
        and block.full_translated_text and block.full_translated_text.strip() and not anchors[i].isEmpty()]
    if not indices:
        return None, False
    font = QFont(base_font)

    def fit(i, position):
        block = blocks[i]
        for size in range(max(14, floor), floor - 1, -1):
            font.setPixelSize(size)
            layout = _layout(block.full_translated_text, block.vertical, block.vertical_rtl,
                             font, screen, tr, position, len(indices))
            if layout:
                return layout

    # On a cramped screen even one glyph can fail. Count once per opening,
    # keeping normal screens lazy so first paint doesn't wrap every paragraph.
    if not previous and min(screen.width(), screen.height()) < 3 * max(14, floor):
        indices = [i for pos, i in enumerate(indices) if fit(i, pos)]
        if not indices:
            return None, True
    position = next((p for p, i in enumerate(indices) if index is None or i >= index), 0)
    while indices:
        i = indices[position]
        layout = fit(i, position)
        if layout:
            break
        indices.pop(position)
        if position == len(indices):
            if previous:
                return None, False
            position = 0
    else:
        return None, True
    if i != index:
        offset = 0
    obstacles = [logical(coords) for j, other in enumerate(blocks) if j != i
                 for coords in (other.xyxy, other.display_bounds, other.overflow_ink) if coords]
    pages, width, height, pad, label_h = layout
    box = _place(anchors[i], screen, width, height, obstacles)
    page = next((n for n, p in enumerate(pages) if p.end > offset), len(pages) - 1)
    return ReadingState(indices, position, pages, page, offset, box, font, pad, label_h), False


def paint_reader(painter, state, tr):
    painter.save()
    painter.translate(state.box.topLeft())
    box = QRect(0, 0, state.box.width(), state.box.height())
    painter.setClipRect(box)
    painter.fillRect(box, QColor(25, 29, 37))
    painter.setFont(state.font)
    painter.setPen(QColor(255, 255, 255))
    for x, y, text in state.pages[state.page].glyphs:
        painter.drawText(x, y, text)
    if state.label_height:
        label = QFont(state.font)
        label.setPixelSize(12)
        painter.setFont(label)
        painter.setPen(QColor(172, 215, 255))
        header, footer = _labels(tr, state.position, len(state.indices), state.page, len(state.pages))
        pad, h = state.padding, state.label_height
        width = box.width() - 2 * pad
        for y, choices in ((pad, header), (box.height() - pad - h, footer)):
            for value in choices:
                if painter.fontMetrics().horizontalAdvance(value) <= width:
                    painter.drawText(QRect(pad, y, width, h), Qt.AlignmentFlag.AlignCenter, value)
                    break
    painter.restore()
