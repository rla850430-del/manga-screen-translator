from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TARGET_FONT_MAP = {
    "일본어": [
        r"C:\Windows\Fonts\YuGothB.ttc",
        r"C:\Windows\Fonts\meiryo.ttc",
        r"C:\Windows\Fonts\msgothic.ttc",
    ],
    "중국어": [
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msjhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
    ],
    "영어": [
        r"C:\Windows\Fonts\malgunbd.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
    ],
}

SCRIPT_FONT_CANDIDATES = {
    ("japanese",): TARGET_FONT_MAP["일본어"],
    ("chinese",): TARGET_FONT_MAP["중국어"],
    ("arabic", "persian", "urdu", "pashto", "hebrew", "yiddish"): [r"C:\Windows\Fonts\arial.ttf"],
    ("hindi", "bengali", "gujarati", "kannada", "malayalam", "marathi", "nepali",
     "odia", "punjabi", "sinhala", "tamil", "telugu"): [r"C:\Windows\Fonts\Nirmala.ttf"],
    ("thai", "lao"): [r"C:\Windows\Fonts\LeelawUI.ttf"],
    ("khmer",): [r"C:\Windows\Fonts\KhmerUI.ttf"],
    ("burmese",): [r"C:\Windows\Fonts\mmrtext.ttf"],
    ("armenian", "georgian"): [r"C:\Windows\Fonts\sylfaen.ttf"],
}

FALLBACK_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\malgunbd.ttf",
    r"C:\Windows\Fonts\malgun.ttf",
    r"C:\Windows\Fonts\NanumGothicBold.ttf",
    r"C:\Windows\Fonts\gulim.ttc",
    r"C:\Windows\Fonts\arialbd.ttf",
]


@dataclass
class OverlayPatch:
    """An RGBA image patch positioned relative to the captured region."""

    x: int
    y: int
    rgba: np.ndarray  # H x W x 4 uint8
    truncated_indices: tuple[int, ...] = ()
    rebuild: Callable[..., OverlayPatch | None] | None = None
    dpr: float = 1.0


@dataclass
class RenderedBlock:
    xyxy: tuple[int, int, int, int]
    source_text: str
    translated_text: str
    vertical: bool
    fg_rgb: tuple[int, int, int]
    bg_rgb: tuple[int, int, int]
    source_layout: SourceLayout | None = None
    preserve_source: bool = False
    widen_horizontal: bool = False
    preserve_color: bool = False
    custom_color: tuple[int, int, int] | None = None
    display_bounds: tuple[int, int, int, int] | None = None
    horizontal_alignment: str = "center"
    vertical_rtl: bool = False
    truncated: bool = False
    full_translated_text: str | None = None


def _place_expanded_text(anchor, width, height, visible, occupied):
    """Find the nearest free placement using the viewport and obstacle edges."""
    left, top, right, bottom = visible
    width, height = min(width, right - left), min(height, bottom - top)

    def clamp(value, start, end):
        return max(start, min(value, end))

    x = clamp((anchor[0] + anchor[2] - width) // 2, left, right - width)
    y = clamp((anchor[1] + anchor[3] - height) // 2, top, bottom - height)
    xs = {left, right - width, x}
    ys = {top, bottom - height, y}
    for x1, y1, x2, y2 in occupied:
        xs.update((clamp(x1 - width, left, right - width), clamp(x2, left, right - width)))
        ys.update((clamp(y1 - height, top, bottom - height), clamp(y2, top, bottom - height)))

    def distance(point):
        px, py = point
        return ((px - x) ** 2 + (py - y) ** 2, py, px)

    def is_free(px, py):
        return all(px + width <= x1 or px >= x2 or py + height <= y1 or py >= y2
                   for x1, y1, x2, y2 in occupied)

    if is_free(x, y):
        return x, y, x + width, y + height
    for px, py in sorted(((px, py) for px in xs for py in ys), key=distance):
        if is_free(px, py):
            return px, py, px + width, py + height
    return x, y, x + width, y + height


def _wrap_expanded_text(text, max_width, measure_width):
    """Wrap anywhere while preserving spaces and explicit empty lines."""
    lines = []
    for paragraph in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = ""
        for char in paragraph:
            candidate = line + char
            if line and measure_width(candidate) > max_width:
                lines.append(line)
                line = char
            else:
                line = candidate
        lines.append(line)
    return lines


def layout_expanded_text(block, anchor, visible, occupied, size, measure, advance, *, scale=1.0):
    """Place all glyphs at the folded font size, clipping only at the visible boundary."""
    max_width = visible[2] - visible[0]
    max_height = visible[3] - visible[1]
    text = block.full_translated_text or block.translated_text
    # Qt draws in logical pixels; the patch rounds that same margin to device pixels.
    inset = math.floor(2 * scale + 0.5)
    if block.vertical:
        chars = [char for char in text if not char.isspace()]
        ink = {char: measure(char) for char in set(chars)}
        cell_width = max(size, max(box[2] - box[0] for box in ink.values()))
        cell_height = max(size, max(box[3] - box[1] for box in ink.values()))
        rows = min(len(chars), max(1, (max_height - 2 * inset) // cell_height))
        columns = math.ceil(len(chars) / rows)
        width = columns * cell_width
        height = rows * cell_height
        glyphs = []
        for index, char in enumerate(chars):
            column, row = divmod(index, rows)
            bx1, by1, bx2, by2 = ink[char]
            column_x = column * cell_width
            if block.vertical_rtl:
                column_x = min(width, max(1, max_width - 2 * inset)) - (column + 1) * cell_width
            x = column_x + (cell_width - (bx2 - bx1)) // 2 - bx1
            y = row * cell_height + (cell_height - (by2 - by1)) // 2 - by1
            glyphs.append((x + inset, y + inset, char))
    else:
        def measured_width(line):
            left, _, right, _ = measure(line)
            return max(advance(line), right - left)

        def wrap(width):
            lines = _wrap_expanded_text(text, max(1, width - 2 * inset), measured_width)
            ink = [measure(line) if line.strip() else (0, 0, 0, 0) for line in lines]
            height = sum(max(size, box[3] - box[1]) for box in ink)
            return lines, ink, height

        preferred_width = min(max_width, max(anchor[2] - anchor[0], 24 * size))
        lines, ink, height = wrap(preferred_width)
        if height + 2 * inset > max_height and preferred_width < max_width:
            lines, ink, _ = wrap(max_width)
        width = max(box[2] - box[0] for box in ink)
        height = 0
        glyphs = []
        for line, (bx1, by1, bx2, by2) in zip(lines, ink):
            spare = width - (bx2 - bx1)
            x = {"left": 0, "right": spare}.get(block.horizontal_alignment, spare // 2)
            if line.strip():
                glyphs.append((x + inset - bx1, height + inset - by1, line))
            height += max(size, by2 - by1)
    bounds = _place_expanded_text(anchor, width + 2 * inset, height + 2 * inset, visible, occupied)
    occupied.append(bounds)
    return bounds, glyphs


def allocate_horizontal_bounds(blocks: list[RenderedBlock], width: int, height: int,
                               ratio: float = 2.5, automatic: bool = True,
                               alignment: str = "center") -> None:
    """Reserve space beside vertical source blocks without covering neighbouring OCR boxes."""
    ratio = min(2.5, max(1.0, float(ratio)))
    originals = [(max(0, min(width, b.xyxy[0])), max(0, min(height, b.xyxy[1])),
                  max(0, min(width, b.xyxy[2])), max(0, min(height, b.xyxy[3]))) for b in blocks]
    for index, block in enumerate(blocks):
        block.horizontal_alignment = alignment if alignment in ("left", "center", "right") else "center"
        block.display_bounds = None
        if not block.widen_horizontal or block.preserve_source:
            continue
        x1, y1, x2, y2 = originals[index]
        if x2 <= x1 or y2 <= y1:
            continue
        low, high = 0, width
        for j, (a, b, c, d) in enumerate(originals):
            if j == index or min(y2, d) <= max(y1, b):
                continue
            shares_gap = blocks[j].widen_horizontal and not blocks[j].preserve_source
            if c <= x1:
                boundary = (c + x1 + 1) // 2 if shares_gap else c + 2
                low = max(low, min(x1, boundary))
            elif a >= x2:
                boundary = (x2 + a + 1) // 2 if shares_gap else a - 2
                high = min(high, max(x2, boundary))
            else:
                # Already-overlapping source boxes cannot be separated by expansion.
                if a < x1:
                    low = max(low, x1)
                if c > x2:
                    high = min(high, x2)
                if a >= x1 and c <= x2:
                    low, high = max(low, x1), min(high, x2)
        desired = min(width, max(x2 - x1, round((x2 - x1) * ratio)))
        center = (x1 + x2) / 2
        if automatic:
            span = min(desired, high - low)
            left = max(low, min(round(center - span / 2), high - span))
            right = left + span
        else:
            left = max(low, round(center - desired / 2))
            right = min(high, round(center - desired / 2) + desired)
        block.display_bounds = (min(left, x1), y1, max(right, x2), y2)



@dataclass(frozen=True)
class SourceRow:
    """Capture-local OCR bounds and ink height measured across its fragments."""

    bounds: tuple[int, int, int, int]
    center_y: float
    median_ink_height: float


@dataclass(frozen=True)
class SourceLayout:
    bounds: tuple[int, int, int, int]
    glyph_size: float
    left_aligned: bool
    rows: tuple[SourceRow, ...] = ()
    median_row_pitch: float | None = None


MIN_LOGICAL_FONT_SIZE = 10
MIN_LINE_GAP = 1


@dataclass(frozen=True)
class PositionedLine:
    """A single horizontal line placed in target coordinates with its ink box."""

    text: str
    x: int
    y: int
    ink_box: tuple[int, int, int, int]


@dataclass(frozen=True)
class HorizontalTextLayout:
    font_size: int
    stroke: int
    lines: tuple[PositionedLine, ...]
    truncated: bool


def _measure_source_rows(
    lines: list[np.ndarray],
    mask: np.ndarray | None,
    frame_size: tuple[int, int] | None = None,
) -> tuple[SourceRow, ...]:
    if mask is not None:
        frame_h, frame_w = mask.shape[:2]
    elif frame_size is not None:
        frame_w, frame_h = frame_size
    else:
        frame_w = frame_h = None

    fragments = []
    for line in lines or ():
        if line.size < 4 or line.size % 2 or not np.isfinite(line).all():
            continue
        points = line.reshape(-1, 2)
        x0, y0 = map(int, points.min(axis=0))
        x1, y1 = map(int, points.max(axis=0))
        if x1 <= x0 or y1 <= y0:
            continue
        if frame_w is not None and frame_h is not None:
            x0 = int(np.clip(x0, 0, frame_w))
            x1 = int(np.clip(x1, 0, frame_w))
            y0 = int(np.clip(y0, 0, frame_h))
            y1 = int(np.clip(y1, 0, frame_h))
        if x1 > x0 and y1 > y0:
            fragments.append((x0, y0, x1, y1))

    groups: list[list[tuple[int, int, int, int]]] = []
    ranges: list[tuple[int, int]] = []
    for fragment in sorted(fragments, key=lambda bounds: (bounds[1] + bounds[3], bounds[0])):
        left, top, right, bottom = fragment
        best = None
        for index, (row_top, row_bottom) in enumerate(ranges):
            overlap = min(bottom, row_bottom) - max(top, row_top)
            height = min(bottom - top, row_bottom - row_top)
            # RapidOCR's 0.35-height center tolerance permits 65% overlap
            # for equal heights. Containment also handles shorter fragments.
            if overlap < 0.65 * height:
                continue
            if any(
                min(right, x1) - max(left, x0)
                > min(0.3 * min(bottom - top, y1 - y0), 0.5 * min(right - left, x1 - x0))
                for x0, y0, x1, y1 in groups[index]
            ):
                continue
            candidate = (-overlap / height, abs(top + bottom - row_top - row_bottom), index)
            if best is None or candidate < best:
                best = candidate
        if best is None:
            groups.append([fragment])
            ranges.append((top, bottom))
        else:
            index = best[2]
            row_top, row_bottom = ranges[index]
            groups[index].append(fragment)
            ranges[index] = (min(top, row_top), max(bottom, row_bottom))

    # Coalesce groups whose vertical centers are nearly identical relative to row height
    # so horizontally overlapping same-row fragments differing by ~1px do not split into 2 rows.
    merged_groups: list[list[tuple[int, int, int, int]]] = []
    merged_ranges: list[tuple[int, int]] = []
    ordered = sorted(
        zip(groups, ranges),
        key=lambda item: ((item[1][0] + item[1][1]) / 2, item[1][0], item[1][1]),
    )
    for group, (top, bottom) in ordered:
        cy = (top + bottom) / 2
        row_h = bottom - top
        if merged_groups:
            prev_top, prev_bottom = merged_ranges[-1]
            prev_cy = (prev_top + prev_bottom) / 2
            prev_h = prev_bottom - prev_top
            min_h = min(row_h, prev_h)
            tol = min(0.4 * min_h, max(1.0, 0.15 * min_h))
            if abs(cy - prev_cy) <= tol:
                merged_groups[-1].extend(group)
                merged_ranges[-1] = (min(top, prev_top), max(bottom, prev_bottom))
                continue
        merged_groups.append(list(group))
        merged_ranges.append((top, bottom))

    rows = []
    for group in merged_groups:
        left, top, right, bottom = np.asarray(group).T
        bounds = (int(left.min()), int(top.min()), int(right.max()), int(bottom.max()))
        heights = []
        for x0, y0, x1, y1 in group:
            height = y1 - y0
            if mask is not None:
                mh, mw = mask.shape[:2]
                roi = mask[y0:min(mh, y1 + 1), x0:min(mw, x1 + 1)]
                if roi.size:
                    _, _, _, ink_height = cv2.boundingRect(roi)
                    if ink_height >= 0.45 * height:
                        height = ink_height
            heights.append(height)
        rows.append(SourceRow(bounds, (bounds[1] + bounds[3]) / 2, float(np.median(heights))))
    return tuple(sorted(rows, key=lambda row: row.center_y))


def measure_source_layout(
    mask: np.ndarray | None,
    box: tuple[int, int, int, int],
    lines: list[np.ndarray],
    vertical: bool,
    prefer_left: bool,
    frame_size: tuple[int, int] | None = None,
) -> SourceLayout:
    if mask is not None:
        frame_h, frame_w = mask.shape[:2]
    elif frame_size is not None:
        frame_w, frame_h = frame_size
    else:
        frame_w = frame_h = None

    rows = () if vertical else _measure_source_rows(lines, mask, frame_size=frame_size)
    pitch = float(np.median(np.diff([row.center_y for row in rows]))) if len(rows) > 1 else None
    # Measure ink before the erasure mask is expanded.
    bounds = []
    thicknesses = []
    if mask is None and rows:
        bounds = [row.bounds for row in rows]
        thicknesses = [row.median_ink_height for row in rows]
    # Pillow still uses the original per-polygon measurements for masked rendering.
    polygons = lines if vertical or mask is not None else []
    if mask is not None and not polygons:
        polygons = [np.asarray(box).reshape(2, 2)]
    for line in polygons:
        if line.size < 4 or line.size % 2 or not np.isfinite(line).all():
            continue
        points = line.reshape(-1, 2)
        x1, y1 = map(int, points.min(axis=0))
        x2, y2 = map(int, points.max(axis=0))
        if x2 <= x1 or y2 <= y1:
            continue
        if frame_w is not None and frame_h is not None:
            x1 = int(np.clip(x1, 0, frame_w))
            x2 = int(np.clip(x2, 0, frame_w))
            y1 = int(np.clip(y1, 0, frame_h))
            y2 = int(np.clip(y2, 0, frame_h))
        if x2 <= x1 or y2 <= y1:
            continue

        line_thickness = x2 - x1 if vertical else y2 - y1
        if mask is not None:
            mh, mw = mask.shape[:2]
            roi = mask[y1:min(mh, y2 + 1), x1:min(mw, x2 + 1)]
            ink_x, ink_y, ink_w, ink_h = cv2.boundingRect(roi)
            ink_thickness = ink_w if vertical else ink_h
            if ink_thickness >= 0.45 * line_thickness:
                x1, y1 = x1 + ink_x, y1 + ink_y
                x2, y2 = x1 + ink_w, y1 + ink_h
                line_thickness = ink_thickness
        bounds.append((int(x1), int(y1), int(x2), int(y2)))
        thicknesses.append(line_thickness)

    if not bounds:
        x1, y1, x2, y2 = box
        return SourceLayout(box, max(1, x2 - x1 if vertical else y2 - y1),
                            prefer_left and not vertical, rows, pitch)

    left, top, right, bottom = np.asarray(bounds).T
    size = float(np.median(thicknesses))
    left_aligned = not vertical and prefer_left
    if not vertical and len(bounds) > 1:
        centers = (left + right) / 2
        if np.ptp(left) + size * 0.2 < np.ptp(centers):
            left_aligned = True
        elif np.ptp(centers) + size * 0.2 < np.ptp(left):
            left_aligned = False

    return SourceLayout((int(left.min()), int(top.min()), int(right.max()), int(bottom.max())),
                        size, left_aligned, rows, pitch)


def _resolve_font_path(preferred: str, target_language: str = "한국어", *, override: str = "") -> str:
    if override:
        try:
            ImageFont.truetype(override, 12)
        except (OSError, ValueError):
            pass
        else:
            return override
    for prefix, candidates in TARGET_FONT_MAP.items():
        if prefix in target_language:
            for c in candidates:
                if Path(c).exists():
                    return c
    language = target_language.strip().casefold().partition(" (")[0]
    for languages, candidates in SCRIPT_FONT_CANDIDATES.items():
        if language in languages:
            for candidate in candidates:
                if Path(candidate).is_file():
                    return candidate
    if preferred and Path(preferred).exists():
        return preferred
    for candidate in FALLBACK_FONT_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    raise FileNotFoundError("렌더링할 TrueType 폰트를 찾을 수 없습니다.")


def _wrap_text_measured(
    text: str,
    measure_width: Callable[[str], int],
    max_width: int,
) -> list[str]:
    """Wrap text by word first, then character-level for CJK or long tokens."""
    lines: list[str] = []
    for paragraph in text.splitlines() or [text]:
        words = paragraph.split(" ")
        current = ""
        for word in words:
            candidate = word if not current else f"{current} {word}"
            if measure_width(candidate) <= max_width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                    current = ""
                if measure_width(word) <= max_width:
                    current = word
                else:
                    buf = ""
                    for ch in word:
                        test = buf + ch
                        if measure_width(test) <= max_width or not buf:
                            buf = test
                        else:
                            lines.append(buf)
                            buf = ch
                    current = buf
        if current:
            lines.append(current)
    return [ln for ln in lines if ln.strip()] or [text]


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[str]:
    """Wrap text by word first, then character-level for CJK or long tokens."""
    def _measure(candidate: str) -> int:
        bbox = draw.textbbox((0, 0), candidate, font=font)
        return bbox[2] - bbox[0]

    return _wrap_text_measured(text, _measure, max_width)


def _ink_box(
    font: ImageFont.FreeTypeFont, text: str, stroke: int,
) -> tuple[int, int, int, int]:
    glyphs, (offset_x, offset_y) = font.getmask2(text, stroke_width=stroke)
    left, top, right, bottom = glyphs.getbbox() or (0, 0, 0, 0)
    return left + offset_x, top + offset_y, right + offset_x, bottom + offset_y


def _fit_vertical_at_size(
    glyphs: str,
    font_path: str,
    size: int,
    bounds: tuple[int, int, int, int],
    source_glyph_size: float | None,
    min_size: int,
):
    x1, y1, x2, y2 = bounds
    box_w, box_h = x2 - x1, y2 - y1
    font = ImageFont.truetype(font_path, size)
    stroke = min(3, size // 9)
    boxes = {char: _ink_box(font, char, stroke) for char in set(glyphs)}
    glyph_w = max(right - left for left, _, right, _ in boxes.values())
    glyph_h = max(bottom - top for _, top, _, bottom in boxes.values())
    if box_w < glyph_w or box_h < glyph_h:
        return None
    row_pitch = max(size, glyph_h) + max(1, round(size * 0.10))
    col_pitch = max(size, glyph_w) + max(1, round(size * 0.15))
    capacity = 1 + (box_h - glyph_h) // row_pitch
    if capacity < 1:
        return None
    columns = [glyphs[start:start + capacity] for start in range(0, len(glyphs), capacity)]
    width = glyph_w + (len(columns) - 1) * col_pitch
    height = glyph_h + (max(map(len, columns)) - 1) * row_pitch
    ink_size = max(glyph_w, glyph_h) - 2 * stroke
    matches_source = source_glyph_size is None or size == min_size or ink_size <= source_glyph_size
    if width <= box_w and height <= box_h and matches_source:
        return font, stroke, boxes, columns, row_pitch, col_pitch, glyph_w, glyph_h, width, height
    return None


def _draw_vertical_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font_path: str,
    bounds: tuple[int, int, int, int],
    center: tuple[float, float],
    min_size: int,
    max_size: int,
    source_glyph_size: float | None,
    fg_color: tuple[int, int, int],
    stroke_color: tuple[int, int, int],
    rtl: bool = False,
    allow_below_floor: bool = False,
) -> bool:
    x1, y1, x2, y2 = bounds
    box_w, box_h = x2 - x1, y2 - y1
    glyphs = "".join(text.split())
    if not glyphs:
        return False
    if box_w <= 0 or box_h <= 0:
        return True

    best = None
    lo, hi = min_size, max(min_size, max_size)
    while lo <= hi:
        size = (lo + hi) // 2
        candidate = _fit_vertical_at_size(glyphs, font_path, size, bounds, source_glyph_size, min_size)
        if candidate is not None:
            best = candidate
            lo = size + 1
        else:
            hi = size - 1

    if best is None:
        if allow_below_floor and min_size > 1:
            return _draw_vertical_text(
                draw, text, font_path, bounds, center, 1, min_size - 1,
                source_glyph_size, fg_color, stroke_color, rtl, allow_below_floor=True,
            )
        # Keep the floor font size and clip cleanly inside bounds with an ellipsis when it fits.
        font = ImageFont.truetype(font_path, min_size)
        stroke = min(3, min_size // 9)
        ellipsis = "…"
        boxes = {char: _ink_box(font, char, stroke) for char in set(glyphs) | {ellipsis}}
        glyph_w = max(right - left for left, _, right, _ in boxes.values())
        glyph_h = max(bottom - top for _, top, _, bottom in boxes.values())
        row_pitch = max(min_size, glyph_h) + max(1, round(min_size * 0.10))
        col_pitch = max(min_size, glyph_w) + max(1, round(min_size * 0.15))
        max_rows = 0 if box_h < glyph_h else 1 + (box_h - glyph_h) // row_pitch
        max_cols = 0 if box_w < glyph_w else 1 + (box_w - glyph_w) // col_pitch
        max_chars = max_rows * max_cols
        cx, cy = center
        if max_chars >= 1:
            visible = (glyphs[:max_chars - 1] + ellipsis) if max_chars > 1 else ellipsis
            columns = [visible[start:start + max_rows] for start in range(0, len(visible), max_rows)]
            width = glyph_w + (len(columns) - 1) * col_pitch
            height = glyph_h + (max(map(len, columns)) - 1) * row_pitch
            left = max(x1, min(round(cx - width / 2), x2 - width))
            top = max(y1, min(round(cy - height / 2), y2 - height))
            for column, chars in enumerate(reversed(columns) if rtl else columns):
                col_x = left + column * col_pitch
                for row, char in enumerate(chars):
                    bx1, by1, bx2, by2 = boxes[char]
                    x = col_x + (glyph_w - (bx2 - bx1)) // 2 - bx1
                    y = top + row * row_pitch + (glyph_h - (by2 - by1)) // 2 - by1
                    draw.text(
                        (x, y), char, font=font, fill=(*fg_color, 255),
                        stroke_width=stroke, stroke_fill=(*stroke_color, 255),
                    )
        else:
            ebx1, eby1, ebx2, eby2 = boxes[ellipsis]
            ew, eh = ebx2 - ebx1, eby2 - eby1
            if ew <= box_w and eh <= box_h:
                left = max(x1, min(round(cx - ew / 2), x2 - ew))
                top = max(y1, min(round(cy - eh / 2), y2 - eh))
                draw.text(
                    (left - ebx1, top - eby1), ellipsis, font=font, fill=(*fg_color, 255),
                    stroke_width=stroke, stroke_fill=(*stroke_color, 255),
                )
        return True

    column_count = len(best[3])
    if column_count > 1:
        desired_rows = (len(glyphs) + column_count - 2) // (column_count - 1)
        compact_size = min(best[0].size - 1, int(box_h / (desired_rows * 1.10)))
        if compact_size >= max(min_size, round(best[0].size * 0.85)):
            compact = _fit_vertical_at_size(
                glyphs, font_path, compact_size, bounds, source_glyph_size, min_size,
            )
            if compact is not None:
                best = compact

    font, stroke, boxes, columns, row_pitch, col_pitch, glyph_w, glyph_h, width, height = best
    cx, cy = center
    left = max(x1, min(round(cx - width / 2), x2 - width))
    top = max(y1, min(round(cy - height / 2), y2 - height))
    for column, chars in enumerate(reversed(columns) if rtl else columns):
        col_x = left + column * col_pitch
        for row, char in enumerate(chars):
            bx1, by1, bx2, by2 = boxes[char]
            x = col_x + (glyph_w - (bx2 - bx1)) // 2 - bx1
            y = top + row * row_pitch + (glyph_h - (by2 - by1)) // 2 - by1
            draw.text(
                (x, y), char, font=font, fill=(*fg_color, 255),
                stroke_width=stroke, stroke_fill=(*stroke_color, 255),
            )
    return False


def _target_source_ink_height(source: SourceLayout | None) -> float | None:
    if source is None:
        return None
    if source.rows:
        return float(np.median([row.median_ink_height for row in source.rows]))
    if source.glyph_size > 0:
        return float(source.glyph_size)
    return None


def _resolve_start_font_size(
    text: str,
    target_ink_height: float,
    floor: int,
    measure_ink_height: Callable[[int, str], int],
) -> int:
    sample = "".join(ch for ch in text if not ch.isspace())[:32] or "Hg"

    def effective_ink_height(size: int) -> int:
        measured = measure_ink_height(size, sample)
        if measured < size * 0.45:
            measured = max(measured, measure_ink_height(size, "Hg"))
        return measured

    if effective_ink_height(floor) >= target_ink_height:
        return floor

    max_cap = max(256, floor)
    lo = floor
    hi = max(floor + 1, min(max_cap, round(target_ink_height * 2.5)))
    while effective_ink_height(hi) < target_ink_height and hi < max_cap:
        hi = min(max_cap, hi * 2)

    best_le = lo
    while lo <= hi:
        mid = (lo + hi) // 2
        if effective_ink_height(mid) <= target_ink_height:
            best_le = mid
            lo = mid + 1
        else:
            hi = mid - 1

    cand_lo = best_le
    cand_hi = min(max_cap, best_le + 1)
    h_lo = effective_ink_height(cand_lo)
    h_hi = effective_ink_height(cand_hi)
    if abs(h_hi - target_ink_height) < abs(h_lo - target_ink_height):
        return cand_hi
    return cand_lo


def _place_lines_vertically(
    heights: list[int],
    y1: int,
    y2: int,
    cy: float,
    size: int,
    source_rows: tuple[SourceRow, ...],
    source_pitch: float | None,
) -> list[int] | None:
    """Return ink top y for each line inside [y1, y2] with >= MIN_LINE_GAP spacing, or None."""
    n = len(heights)
    if n == 0:
        return []
    box_h = y2 - y1
    sum_h = sum(heights)
    min_total_h = sum_h + MIN_LINE_GAP * (n - 1)
    if min_total_h > box_h:
        return None

    def fits_with_gap(tops: list[int]) -> bool:
        if tops[0] < y1 or tops[-1] + heights[-1] > y2:
            return False
        for i in range(n - 1):
            if tops[i + 1] < tops[i] + heights[i] + MIN_LINE_GAP:
                return False
        return True

    if source_rows and n == len(source_rows):
        exact_tops = [round(row.center_y - h / 2) for row, h in zip(source_rows, heights)]
        if fits_with_gap(exact_tops):
            return exact_tops
        if n == 1:
            return [max(y1, min(exact_tops[0], y2 - heights[0]))]
        mean_h = sum_h / n
        if source_pitch is not None:
            ref_gap = max(MIN_LINE_GAP, int(round(source_pitch - mean_h)))
        else:
            ref_gap = max(MIN_LINE_GAP, round(size * 0.18))
        max_gap = (box_h - sum_h) // (n - 1)
        gap = max(MIN_LINE_GAP, min(ref_gap, max_gap))
        total_h = sum_h + gap * (n - 1)
        rows_mid = (source_rows[0].center_y + source_rows[-1].center_y) / 2
        start_y = max(y1, min(round(rows_mid - total_h / 2), y2 - total_h))
        tops: list[int] = []
        cur = start_y
        for h in heights:
            tops.append(cur)
            cur += h + gap
        return tops

    if source_rows:
        first_cy = source_rows[0].center_y
        first_top = max(y1, min(round(first_cy - heights[0] / 2), y2 - heights[0]))
        if n == 1:
            return [first_top]
        base_pitch = (
            source_pitch
            if source_pitch is not None
            else max(heights) + max(MIN_LINE_GAP, round(size * 0.18))
        )
        anchor_cy = first_top + heights[0] / 2
        natural_tops = [round(anchor_cy + i * base_pitch - heights[i] / 2) for i in range(n)]
        if fits_with_gap(natural_tops):
            return natural_tops

        mean_h = sum_h / n
        ref_gap = max(MIN_LINE_GAP, int(round(base_pitch - mean_h)))
        avail_from_first = y2 - first_top
        if avail_from_first >= min_total_h:
            gap = max(MIN_LINE_GAP, min(ref_gap, (avail_from_first - sum_h) // (n - 1)))
            start_y = first_top
        else:
            gap = max(MIN_LINE_GAP, min(ref_gap, (box_h - sum_h) // (n - 1)))
            total_h = sum_h + gap * (n - 1)
            start_y = max(y1, min(first_top, y2 - total_h))
        tops = []
        cur = start_y
        for h in heights:
            tops.append(cur)
            cur += h + gap
        return tops

    ref_gap = max(MIN_LINE_GAP, round(size * 0.18))
    gap = max(MIN_LINE_GAP, min(ref_gap, (box_h - sum_h) // (n - 1))) if n > 1 else 0
    total_h = sum_h + gap * (n - 1)
    start_y = max(y1, min(round(cy - total_h / 2), y2 - total_h))
    tops = []
    cur = start_y
    for h in heights:
        tops.append(cur)
        cur += h + gap
    return tops


def _position_lines(
    lines: list[str],
    boxes: list[tuple[int, int, int, int]],
    tops: list[int],
    box: tuple[int, int, int, int],
    stroke: int,
    source: SourceLayout | None,
    widen_horizontal: bool,
    horizontal_alignment: str,
) -> tuple[PositionedLine, ...]:
    x1, _, x2, _ = box
    cx = (source.bounds[0] + source.bounds[2]) / 2 if source is not None else (x1 + x2) / 2
    left_aligned = not widen_horizontal and source is not None and source.left_aligned
    widths = [bx2 - bx1 for bx1, _, bx2, _ in boxes]
    text_width = max(widths) if widths else 0
    source_left = source.bounds[0] if source is not None else x1
    left_anchor = max(x1, min(source_left - stroke, x2 - text_width))

    positioned: list[PositionedLine] = []
    for line, ink_box, top, width in zip(lines, boxes, tops, widths):
        if widen_horizontal:
            if horizontal_alignment == "left":
                tx = x1
            elif horizontal_alignment == "right":
                tx = x2 - width
            else:
                tx = x1 + (x2 - x1 - width) // 2
        elif left_aligned:
            tx = left_anchor
        else:
            tx = max(x1, min(round(cx - width / 2), x2 - width))
        tx = max(x1, min(tx, x2 - width))
        positioned.append(PositionedLine(line, tx, top, ink_box))
    return tuple(positioned)


def _truncate_lines_at_floor(
    lines: list[str],
    boxes: list[tuple[int, int, int, int]],
    box: tuple[int, int, int, int],
    cy: float,
    floor: int,
    stroke: int,
    source: SourceLayout | None,
    source_rows: tuple[SourceRow, ...],
    widen_horizontal: bool,
    horizontal_alignment: str,
    measure_line: Callable[[int, str, int], tuple[int, int, int, int]],
) -> HorizontalTextLayout:
    x1, y1, x2, y2 = box
    box_w, box_h = x2 - x1, y2 - y1
    ellipsis = "…"

    visible_count = 0
    used_h = 0
    for bx1, by1, bx2, by2 in boxes:
        h = by2 - by1
        w = bx2 - bx1
        next_h = h if visible_count == 0 else used_h + MIN_LINE_GAP + h
        if next_h > box_h:
            break
        visible_count += 1
        used_h = next_h
        if w > box_w:
            break

    while visible_count > 0:
        kept_lines = list(lines[:visible_count - 1])
        kept_boxes = list(boxes[:visible_count - 1])
        prev_h = sum(b[3] - b[1] for b in kept_boxes)
        if kept_boxes:
            prev_h += MIN_LINE_GAP * len(kept_boxes)
        remaining_h = box_h - prev_h

        raw_last = lines[visible_count - 1].rstrip()
        if raw_last.endswith(ellipsis):
            raw_last = raw_last[:-1].rstrip()

        chosen_text: str | None = None
        chosen_box: tuple[int, int, int, int] | None = None
        for end in range(len(raw_last), -1, -1):
            prefix = raw_last[:end].rstrip()
            candidate = f"{prefix}{ellipsis}"
            cand_box = measure_line(floor, candidate, stroke)
            cw = cand_box[2] - cand_box[0]
            ch = cand_box[3] - cand_box[1]
            if cw <= box_w and ch <= remaining_h:
                chosen_text = candidate
                chosen_box = cand_box
                break

        if chosen_text is not None and chosen_box is not None:
            final_lines = kept_lines + [chosen_text]
            final_boxes = kept_boxes + [chosen_box]
            final_heights = [b[3] - b[1] for b in final_boxes]
            total_h = sum(final_heights) + MIN_LINE_GAP * (len(final_heights) - 1)
            if source_rows:
                first_top = max(
                    y1,
                    min(round(source_rows[0].center_y - final_heights[0] / 2), y2 - total_h),
                )
            else:
                first_top = max(y1, min(round(cy - total_h / 2), y2 - total_h))
            tops: list[int] = []
            cur = first_top
            for h in final_heights:
                tops.append(cur)
                cur += h + MIN_LINE_GAP
            positioned = _position_lines(
                final_lines, final_boxes, tops, box, stroke,
                source, widen_horizontal, horizontal_alignment,
            )
            return HorizontalTextLayout(floor, stroke, positioned, truncated=True)

        visible_count -= 1

    ellipsis_box = measure_line(floor, ellipsis, stroke)
    ew = ellipsis_box[2] - ellipsis_box[0]
    eh = ellipsis_box[3] - ellipsis_box[1]
    if ew <= box_w and eh <= box_h:
        if source_rows:
            first_top = max(y1, min(round(source_rows[0].center_y - eh / 2), y2 - eh))
        else:
            first_top = max(y1, min(round(cy - eh / 2), y2 - eh))
        positioned = _position_lines(
            [ellipsis], [ellipsis_box], [first_top], box, stroke,
            source, widen_horizontal, horizontal_alignment,
        )
        return HorizontalTextLayout(floor, stroke, positioned, truncated=True)

    return HorizontalTextLayout(floor, stroke, (), truncated=True)


def layout_horizontal_text(
    text: str,
    box: tuple[int, int, int, int],
    *,
    auto: bool,
    min_size: int,
    max_size: int,
    source: SourceLayout | None,
    widen_horizontal: bool,
    horizontal_alignment: str,
    fallback_start_size: int,
    stroke_for_size: Callable[[int], int],
    measure_ink_height: Callable[[int, str], int],
    measure_advance: Callable[[int, str], int],
    measure_line: Callable[[int, str, int], tuple[int, int, int, int]],
    min_floor: int = MIN_LOGICAL_FONT_SIZE,
    wrap_text: Callable[[int, str, int], list[str]] | None = None,
) -> HorizontalTextLayout:
    """Place horizontal text inside a fixed box following the stage-2 layout policy."""
    x1, y1, x2, y2 = box
    box_w, box_h = x2 - x1, y2 - y1
    base_floor = max(1, min_floor)
    floor = base_floor if (auto or widen_horizontal) else max(base_floor, min_size)
    if box_w <= 0 or box_h <= 0:
        return HorizontalTextLayout(floor, stroke_for_size(floor), (), truncated=bool(text.strip()))

    if auto and source is not None:
        target_ink = _target_source_ink_height(source)
        if target_ink is not None:
            start_size = _resolve_start_font_size(text, target_ink, floor, measure_ink_height)
        else:
            start_size = max(floor, fallback_start_size)
    elif auto:
        start_size = max(floor, fallback_start_size)
    else:
        start_size = max(floor, max_size)

    source_rows = () if (source is None or widen_horizontal) else source.rows
    source_pitch = None if (source is None or widen_horizontal) else source.median_row_pitch
    cy = (source.bounds[1] + source.bounds[3]) / 2 if source is not None else (y1 + y2) / 2

    floor_attempt: tuple[list[str], list[tuple[int, int, int, int]], int] | None = None
    for size in range(start_size, floor - 1, -1):
        stroke = stroke_for_size(size)
        wrap_width = max(1, box_w - 2 * stroke)
        if wrap_text is not None:
            lines = wrap_text(size, text, wrap_width)
        else:
            lines = _wrap_text_measured(text, lambda s, sz=size: measure_advance(sz, s), wrap_width)
        boxes = [measure_line(size, line, stroke) for line in lines]
        if size == floor:
            floor_attempt = (lines, boxes, stroke)
        max_w = max((b[2] - b[0] for b in boxes), default=0)
        if max_w > box_w:
            continue
        heights = [b[3] - b[1] for b in boxes]
        tops = _place_lines_vertically(heights, y1, y2, cy, size, source_rows, source_pitch)
        if tops is not None:
            positioned = _position_lines(
                lines, boxes, tops, box, stroke,
                source, widen_horizontal, horizontal_alignment,
            )
            return HorizontalTextLayout(size, stroke, positioned, truncated=False)

    assert floor_attempt is not None
    lines, boxes, stroke = floor_attempt
    return _truncate_lines_at_floor(
        lines, boxes, box, cy, floor, stroke,
        source, source_rows, widen_horizontal, horizontal_alignment, measure_line,
    )


def _fit_text_layout(
    draw: ImageDraw.ImageDraw,
    text: str,
    font_path: str,
    box_w: int,
    box_h: int,
    min_size: int,
    max_size: int,
    source_glyph_size: float | None,
) -> tuple[ImageFont.FreeTypeFont, list[str], list[tuple[int, int, int, int]], int] | None:
    # Include the outline when fitting glyphs into the available space.
    best = None
    lo, hi = min_size, max_size
    while lo <= hi:
        size = (lo + hi) // 2
        font = ImageFont.truetype(font_path, size)
        stroke = min(3, size // 9)
        lines = _wrap_text(draw, text, font, max(1, box_w - 2 * stroke))
        boxes = [_ink_box(font, line, stroke) for line in lines]
        heights = [bottom - top for _, top, _, bottom in boxes]
        gap = max(1, round(size * 0.18))
        total_h = sum(heights) + gap * (len(lines) - 1)
        max_width = max(right - left for left, _, right, _ in boxes)
        matches_source = source_glyph_size is None or max(heights) - 2 * stroke <= source_glyph_size
        if total_h <= box_h and max_width <= box_w and matches_source:
            best = font, lines, boxes, gap
            lo = size + 1
        else:
            hi = size - 1
    return best



def parse_text_color(value: str) -> tuple[int, int, int] | None:
    if not isinstance(value, str) or len(value) != 7 or not value.startswith("#"):
        return None
    try:
        return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))
    except ValueError:
        return None


def contrast_outline(color: tuple[int, int, int]) -> tuple[int, int, int]:
    luminance = sum(c * k for c, k in zip(color, (0.299, 0.587, 0.114)))
    return (15, 15, 20) if luminance >= 128 else (255, 255, 255)


def _choose_text_colors(
    fg_rgb: tuple[int, int, int],
    bg_rgb: tuple[int, int, int],
    inpainted_patch_rgb: np.ndarray,
    local_xyxy: tuple[int, int, int, int],
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Choose crisp foreground & outline colors based on actual inpainted background."""
    x1, y1, x2, y2 = local_xyxy
    crop = inpainted_patch_rgb[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
    if crop.size > 0:
        mean_lum = float(np.mean(crop) / 255.0)
    else:
        mean_lum = (0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]) / 255.0

    if mean_lum >= 0.55:
        # Light speech bubble: dark ink text with white halo
        fg = fg_rgb if (0.299 * fg_rgb[0] + 0.587 * fg_rgb[1] + 0.114 * fg_rgb[2]) < 110 else (18, 18, 22)
        stroke = (255, 255, 255)
    else:
        # Dark background/narration box: bright text with dark outline
        fg = (250, 250, 252)
        stroke = (15, 15, 20)
    return fg, stroke


def build_overlay_patch(
    inpainted_bgr: np.ndarray,
    text_mask: np.ndarray,
    blocks: list[RenderedBlock],
    font_path: str,
    min_font_size: int = MIN_LOGICAL_FONT_SIZE,
    max_font_size: int = 28,
    target_language: str = "한국어",
    auto_font_size: bool = True,
    overlay_font_path: str = "",
    allow_overflow: bool = False,
    dpr: float = 1.0,
    *,
    expanded_indices: tuple[int, ...] = (),
    visible_bounds: tuple[int, int, int, int] | None = None,
) -> OverlayPatch | None:
    """
    Create a single RGBA overlay patch where ONLY erased text areas + rendered
    translated text are opaque, keeping non-text artwork 100% transparent.
    """
    if not blocks or all(blk.preserve_source for blk in blocks):
        return None

    h, w = inpainted_bgr.shape[:2]
    resolved_font = _resolve_font_path(font_path, target_language=target_language, override=overlay_font_path)

    # Alpha mask: cover erased text pixels (soft feathered) + area needed for Korean text
    alpha_mask = np.zeros((h, w), dtype=np.uint8)
    if text_mask is not None and text_mask.shape[:2] == (h, w):
        alpha_mask = np.maximum(alpha_mask, (text_mask > 0).astype(np.uint8) * 255)

    # Also ensure the inner box where original text lived is cleanly covered with inpainted bg
    for blk in blocks:
        if blk.preserve_source:
            continue
        x1, y1, x2, y2 = blk.xyxy
        cv2.rectangle(alpha_mask, (max(0, x1), max(0, y1)), (min(w - 1, x2), min(h - 1, y2)), 255, -1)

    for blk in blocks:
        if blk.preserve_source:
            x1, y1, x2, y2 = blk.xyxy
            alpha_mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 0

    # Feather edges gently for seamless blend with underlying live window
    dilated = cv2.dilate(alpha_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    feathered = cv2.GaussianBlur(dilated, (7, 7), 0)
    alpha_mask = np.maximum(alpha_mask, feathered)

    rgb = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)
    pil_rgba = Image.fromarray(np.dstack([rgb, alpha_mask]), mode="RGBA")
    draw = ImageDraw.Draw(pil_rgba)
    font_cache: dict[int, ImageFont.FreeTypeFont] = {}

    def _get_font(size: int) -> ImageFont.FreeTypeFont:
        font = font_cache.get(size)
        if font is None:
            font = ImageFont.truetype(resolved_font, size)
            font_cache[size] = font
        return font

    # Convert logical font floor and configured sizes to physical capture pixels once.
    scale = float(dpr) if dpr and dpr > 0 else 1.0
    floor_px = max(1, math.ceil(MIN_LOGICAL_FONT_SIZE * scale))
    scaled_min_font = max(1, math.ceil(min_font_size * scale))
    scaled_max_font = max(1, round(max_font_size * scale))

    expanded_blocks = []
    for index, blk in enumerate(blocks):
        if blk.preserve_source or not blk.translated_text.strip():
            continue
        blk.full_translated_text = blk.translated_text
        blk.truncated = False

        x1, y1, x2, y2 = blk.xyxy
        source = blk.source_layout
        left, top, right, bottom = source.bounds if source else blk.xyxy
        cx, cy = (left + right) / 2, (top + bottom) / 2

        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)

        glyph_size = source.glyph_size if auto_font_size and source else None
        vert_floor = floor_px if (auto_font_size or blk.widen_horizontal) else max(floor_px, scaled_min_font)
        if glyph_size is None:
            min_size = vert_floor
            max_size = max(vert_floor, scaled_max_font)
        else:
            min_size = vert_floor
            max_size = max(vert_floor, round(glyph_size * 2))

        fg_color, stroke_color = _choose_text_colors(
            blk.fg_rgb, blk.bg_rgb, rgb, (x1, y1, x2, y2)
        )
        if blk.custom_color is not None or blk.preserve_color:
            fg_color = blk.custom_color if blk.custom_color is not None else blk.fg_rgb
            stroke_color = contrast_outline(fg_color)
        if blk.display_bounds is not None:
            dx1, dy1, dx2, dy2 = blk.display_bounds
            x1, y1, x2, y2 = max(0, dx1), max(0, dy1), min(w, dx2), min(h, dy2)
        if index in expanded_indices:
            blk.truncated = True
            expanded_blocks.append((blk, (x1, y1, x2, y2), _get_font(min_size), fg_color, stroke_color))
            continue
        overflow_mode = allow_overflow and not blk.widen_horizontal
        if overflow_mode:
            # Keep the preferred size and give the text room along its writing direction.
            min_size = max_size = max(1, round(glyph_size)) if glyph_size is not None else scaled_max_font
            glyph_size = None
            if blk.vertical:
                height = min(h, max(y2 - y1, max_size * 4))
                y1 = max(0, min(round(cy - height / 2), h - height))
                y2 = y1 + height
                x1, x2 = 0, w
            else:
                width = min(w, max(x2 - x1, max_size * 4))
                x1 = max(0, min(round(cx - width / 2), w - width))
                x2 = x1 + width
                y1, y2 = 0, h
        if blk.vertical:
            blk.truncated = _draw_vertical_text(
                draw, blk.translated_text, resolved_font, (x1, y1, x2, y2),
                (cx, cy), min_size, max_size, glyph_size, fg_color, stroke_color,
                blk.vertical_rtl, allow_below_floor=overflow_mode,
            )
            continue

        if overflow_mode:
            layout = _fit_text_layout(
                draw, blk.translated_text, resolved_font, x2 - x1, y2 - y1,
                min_size, max_size, glyph_size,
            )
            if layout is None:
                layout = _fit_text_layout(
                    draw, blk.translated_text, resolved_font, x2 - x1, y2 - y1,
                    1, max(1, min_size - 1), glyph_size,
                )
            if layout is None:
                continue

            font, lines, boxes, gap = layout
            stroke = min(3, font.size // 9)
            total_h = sum(bb[3] - bb[1] for bb in boxes) + gap * (len(lines) - 1)
            cur_y = max(y1, min(round(cy - total_h / 2), y2 - total_h))
            left_aligned = source is not None and source.left_aligned
            text_width = max(bb[2] - bb[0] for bb in boxes)
            left_anchor = max(x1, min(left - stroke, x2 - text_width))

            for line, (bx1, by1, bx2, by2) in zip(lines, boxes):
                width = bx2 - bx1
                if left_aligned:
                    tx = left_anchor
                else:
                    tx = max(x1, min(round(cx - width / 2), x2 - width))
                draw.text(
                    (tx - bx1, cur_y - by1),
                    line,
                    font=font,
                    fill=(*fg_color, 255),
                    stroke_width=stroke,
                    stroke_fill=(*stroke_color, 255),
                )
                cur_y += by2 - by1 + gap
            continue

        hlayout = layout_horizontal_text(
            blk.translated_text,
            (x1, y1, x2, y2),
            auto=auto_font_size,
            min_size=scaled_min_font,
            max_size=scaled_max_font,
            min_floor=floor_px,
            source=source,
            widen_horizontal=blk.widen_horizontal,
            horizontal_alignment=blk.horizontal_alignment,
            fallback_start_size=scaled_max_font,
            stroke_for_size=lambda sz: min(3, sz // 9),
            measure_ink_height=lambda sz, sample: (
                (lambda b: b[3] - b[1])(_ink_box(_get_font(sz), sample, 0))
            ),
            measure_advance=lambda sz, s: (
                (lambda b: b[2] - b[0])(draw.textbbox((0, 0), s, font=_get_font(sz)))
            ),
            measure_line=lambda sz, s, st: _ink_box(_get_font(sz), s, st),
        )
        blk.truncated = hlayout.truncated
        font = _get_font(hlayout.font_size)
        for placed in hlayout.lines:
            bx1, by1, _, _ = placed.ink_box
            draw.text(
                (placed.x - bx1, placed.y - by1),
                placed.text,
                font=font,
                fill=(*fg_color, 255),
                stroke_width=hlayout.stroke,
                stroke_fill=(*stroke_color, 255),
            )

    if expanded_blocks:
        visible = visible_bounds if visible_bounds is not None else (0, 0, w, h)
        occupied = [blk.display_bounds or blk.xyxy for index, blk in enumerate(blocks)
                    if index not in expanded_indices]
        if visible[0] < visible[2] and visible[1] < visible[3]:
            for blk, anchor, font, fg_color, stroke_color in expanded_blocks:
                stroke = min(3, font.size // 9)
                bounds, glyphs = layout_expanded_text(
                    blk, anchor, visible, occupied, font.size,
                    lambda s: _ink_box(font, s, stroke),
                    font.getlength,
                    scale=scale,
                )
                x1, y1, x2, y2 = bounds
                layer = Image.new("RGBA", (x2 - x1, y2 - y1))
                expanded_draw = ImageDraw.Draw(layer)
                for x, y, value in glyphs:
                    expanded_draw.text((x, y), value, font=font, fill=(*fg_color, 255),
                                       stroke_width=stroke, stroke_fill=(*stroke_color, 255))
                pil_rgba.alpha_composite(layer, (x1, y1))

    rgba_np = np.array(pil_rgba, dtype=np.uint8)
    # Leave failed translations transparent, including when LaMa ran concurrently.
    for blk in blocks:
        if blk.preserve_source:
            x1, y1, x2, y2 = blk.xyxy
            rgba_np[max(0, y1):min(h, y2), max(0, x1):min(w, x2), 3] = 0
    rebuild = partial(
        build_overlay_patch, inpainted_bgr, text_mask, blocks, font_path,
        min_font_size, max_font_size, target_language, auto_font_size,
        overlay_font_path, allow_overflow,
    )
    truncated = tuple(index for index, blk in enumerate(blocks) if blk.truncated)
    return OverlayPatch(x=0, y=0, rgba=rgba_np, truncated_indices=truncated, rebuild=rebuild, dpr=dpr)
