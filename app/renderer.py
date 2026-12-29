from __future__ import annotations

from dataclasses import dataclass, field, replace
from bisect import bisect_right
from functools import lru_cache, partial
from itertools import accumulate
import math
from pathlib import Path
from statistics import median
from typing import Callable

import cv2
import numpy as np
import regex
from PIL import Image, ImageDraw, ImageFont

from app.config import MIN_LOGICAL_FONT_SIZE, MIN_MANUAL_FONT_SIZE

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
    visible_bounds: tuple[int, int, int, int] | None = None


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
    match_source_width: bool = False
    group_language: str = ""
    # Retain only this block's most recent screen layout. No font, painter or frame references.
    _layout_cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)


def _place_expanded_text(anchor, width, height, visible, occupied):
    """Find the nearest free placement using the viewport and obstacle edges."""
    left, top, right, bottom = visible
    width, height = min(width, right - left), min(height, bottom - top)

    def clamp(value, start, end):
        return max(start, min(value, end))

    centered_x = (anchor[0] + anchor[2] - width) // 2
    centered_y = (anchor[1] + anchor[3] - height) // 2
    x = clamp(centered_x, left, right - width)
    y = clamp(centered_y, top, bottom - height)
    xs = {left, right - width, x}
    ys = {top, bottom - height, y}
    for x1, y1, x2, y2 in occupied:
        xs.update((clamp(x1 - width, left, right - width), clamp(x2, left, right - width)))
        ys.update((clamp(y1 - height, top, bottom - height), clamp(y2, top, bottom - height)))

    def distance(point):
        px, py = point
        return ((px - centered_x) ** 2 + (py - centered_y) ** 2, py, px)

    def is_free(px, py):
        return (px < anchor[2] and px + width > anchor[0]
                and py < anchor[3] and py + height > anchor[1]) and all(
                   px + width <= x1 or px >= x2 or py + height <= y1 or py >= y2
                   for x1, y1, x2, y2 in occupied)

    if is_free(x, y):
        return x, y, x + width, y + height
    for px, py in sorted(((px, py) for px in xs for py in ys), key=distance):
        if is_free(px, py):
            return px, py, px + width, py + height
    return x, y, x + width, y + height


def layout_expanded_text(block, anchor, visible, occupied, size, measure, advance, *,
                         unit_advance=None,
                         scale=1.0, has_middle_dot=lambda: True, stroke=0):
    """Place all glyphs at the folded font size, clipping only at the visible boundary."""
    max_width = visible[2] - visible[0]
    max_height = visible[3] - visible[1]
    text = _display_text(block.full_translated_text or block.translated_text, has_middle_dot)
    # Qt draws in logical pixels; the patch rounds that same margin to device pixels.
    inset = math.floor(2 * scale + 0.5)
    if block.vertical:
        chars = _vertical_glyphs(text)
        ink = {char: measure(char) for char in set(chars)}
        cell_width = max(size, max((box[2] - box[0] for box in ink.values()), default=0))
        cell_height = max(size, max((box[3] - box[1] for box in ink.values()), default=0))
        rows = max(1, (max_height - 2 * inset) // cell_height)
        columns = _vertical_columns(text, rows, max(1, (max_width - 2 * inset) // cell_width),
                                    allow_split=True)
        width = len(columns) * cell_width
        height = max(1, max(map(len, columns))) * cell_height
        glyphs = []
        for column, chars in enumerate(columns):
            column_x = column * cell_width
            if block.vertical_rtl:
                column_x = min(width, max(1, max_width - 2 * inset)) - (column + 1) * cell_width
            for row, char in enumerate(chars):
                bx1, by1, bx2, by2 = ink[char]
                x = column_x + (cell_width - (bx2 - bx1)) // 2 - bx1
                y = row * cell_height + (cell_height - (by2 - by1)) // 2 - by1
                glyphs.append((x + inset, y + inset, char))
    else:
        @lru_cache(maxsize=None)
        def measured_width(line):
            return advance(line) + 2 * stroke

        def wrap(width, *, compact=False):
            limit = max(1, width - 2 * inset)
            lines = _wrap_text_verified(text, measured_width, limit, unit_advance,
                                        compact=compact, stroke=stroke)
            ink = [measure(line) if line.strip() else (0, 0, 0, 0) for line in lines]
            height = sum(max(size, box[3] - box[1]) for box in ink)
            return lines, ink, height

        preferred_width = min(max_width, max(anchor[2] - anchor[0], 24 * size))
        lines, ink, height = wrap(preferred_width)
        if height + 2 * inset > max_height and preferred_width < max_width:
            lines, ink, height = wrap(max_width)
        if height + 2 * inset > max_height:
            compact_lines, compact_ink, compact_height = wrap(max_width, compact=True)
            if compact_height < height:
                lines, ink = compact_lines, compact_ink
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
    *, align_rows: bool = False,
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
    ink_bounds = (int(left.min()), int(top.min()), int(right.max()), int(bottom.max()))
    if align_rows and rows:
        # Use the same geometry and tolerance as the maskless path.
        left, _, right, _ = np.asarray([row.bounds for row in rows]).T
        tolerance = np.median([row.bounds[3] - row.bounds[1] for row in rows]) * 0.2
    else:
        tolerance = size * 0.2
    if not vertical and len(left) > 1:
        centers = (left + right) / 2
        if np.ptp(left) + tolerance < np.ptp(centers):
            left_aligned = True
        elif np.ptp(centers) + tolerance < np.ptp(left):
            left_aligned = False

    return SourceLayout(ink_bounds, size, left_aligned, rows, pitch)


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


_GRAPHEME = regex.compile(r"\X")
_NUMBER_WITH_UNIT = regex.compile(r"\d+[가-힣]?")
_CJK_BREAKABLE = regex.compile(r"[\p{Han}\p{Hiragana}\p{Katakana}ー]")
_BRACKET_PAIRS = dict(zip("([「『【《〈“‘", ")]」』】》〉”’"))
_OPENING_BRACKETS = frozenset(_BRACKET_PAIRS)
_CLOSING_BRACKETS = frozenset(_BRACKET_PAIRS.values())
_NO_LINE_START = _CLOSING_BRACKETS | frozenset("、。!?！？，.,…")
_WORD_PUNCTUATION = frozenset(".,…")


def _display_text(text, has_middle_dot):
    return text if "・" not in text or has_middle_dot() else text.replace("・", "·")


def _pillow_has_middle_dot(font):
    def bitmap(char):
        mask = font.getmask(char)
        return mask.size, bytes(mask)

    return bitmap("・") != bitmap("\U0010ffff")


def _visible_wrap_lines(text, max_width, unit_advance, measure_width):
    """Yield only the leading lines requested by the truncation path."""
    for paragraph in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        units = _GRAPHEME.findall(paragraph.strip())
        if not units:
            yield ""
            continue
        widths = list(accumulate(map(unit_advance, units), initial=0))
        start = 0
        while start < len(units):
            limit = max(start + 1, bisect_right(widths, widths[start] + max_width, lo=start + 1) - 1)
            end = limit
            while end > start + 1 and measure_width("".join(units[start:end]).rstrip()) > max_width:
                end -= 1
            for boundary in range(end, start, -1):
                if boundary == len(units) or (
                    units[boundary][0] not in _NO_LINE_START
                    and (units[boundary].isspace() or units[boundary - 1].isspace()
                         or _CJK_BREAKABLE.match(units[boundary - 1]))
                ):
                    end = boundary
                    break
            yield "".join(units[start:end]).rstrip()
            start = end
            while start < len(units) and units[start].isspace():
                start += 1


def _wrap_text_measured(
    text, measure_width, max_width, *, split_words=False, compact=False, require_whole_words=False,
    fits_at_floor=None, count_cells=False, candidate_advance=None, candidate_width=None,
):
    """Choose boundaries in grapheme units with measurements from the renderer."""
    lines = []
    for paragraph in text.strip().replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        paragraph = paragraph.strip()
        if not paragraph or measure_width(paragraph) <= max_width:
            lines.append(paragraph)
            continue
        units = _GRAPHEME.findall(paragraph)
        count = len(units)
        spaces = [unit.isspace() for unit in units]
        cell_counts = list(accumulate((not space for space in spaces), initial=0)) if count_cells else None
        advances = (list(accumulate(map(candidate_advance, units), initial=0))
                    if candidate_advance is not None else None)
        cjk = [bool(_CJK_BREAKABLE.match(unit)) for unit in units]
        number_offsets = {
            offset for match in _NUMBER_WITH_UNIT.finditer(paragraph)
            if not require_whole_words or fits_at_floor is None or fits_at_floor(match[0])
            for offset in range(match.start() + 1, match.end())
        }
        number_interiors = set()
        offset = 0
        for index, unit in enumerate(units):
            if offset in number_offsets:
                number_interiors.add(index)
            offset += len(unit)
        bracket_interiors = set()
        protected_brackets = set()
        openings = []
        for index, unit in enumerate(units):
            if unit[0] in _OPENING_BRACKETS:
                openings.append((index, _BRACKET_PAIRS[unit[0]]))
            elif openings and unit[0] == openings[-1][1]:
                opening, _ = openings.pop()
                edges = range(opening + 1, index + 1)
                bracket_interiors.update(edges)
                if require_whole_words and not any(cjk[opening:index + 1]) and (
                    fits_at_floor is None or fits_at_floor("".join(units[opening:index + 1]))
                ):
                    protected_brackets.update(edges)
        protected = protected_brackets | number_interiors if require_whole_words else set()
        start = 0
        while start < count:
            if spaces[start] or cjk[start]:
                start += 1
                continue
            end = start + 1
            while end < count and not spaces[end] and not cjk[end]:
                end += 1
            word = "".join(units[start:end])
            if require_whole_words and (fits_at_floor is None or fits_at_floor(word)):
                protected.update(range(start + 1, end))
            elif not require_whole_words and not (split_words or compact) and measure_width(word) <= max_width:
                protected.update(range(start + 1, end))
            start = end

        scores = [(0, 0, 0, 0, 0, 0)] * (count + 1)
        choices = [count] * count
        candidates = [[] for _ in units]
        ends = [
            end for end in range(1, count + 1)
            if not spaces[end - 1] and (not require_whole_words or end not in protected)
        ]
        next_starts = [count] * (count + 1)
        end_penalties = [(0, 0, False, False)] * (count + 1)
        for end in range(count - 1, 0, -1):
            next_starts[end] = next_starts[end + 1] if spaces[end] else end
            last_char = units[end - 1][-1]
            crosses_word = not spaces[end] and not (cjk[end - 1] or cjk[end])
            is_protected = end in protected
            bracket_boundary = (
                not is_protected and not spaces[end]
                and (units[end][0] in _OPENING_BRACKETS or last_char in _CLOSING_BRACKETS)
            )
            word_split = int(end in bracket_interiors or (crosses_word and not bracket_boundary))
            word_split += int(end in number_interiors)
            end_penalties[end] = (int(last_char in _OPENING_BRACKETS), word_split,
                                  bracket_boundary, is_protected)
        record_candidates = bool(protected) and not compact
        for start in range(count - 1, -1, -1):
            if require_whole_words and start in protected:
                continue
            if spaces[start]:
                scores[start], choices[start] = scores[start + 1], start + 1
                continue
            best = None
            last = len(ends)
            if advances is not None:
                limit = bisect_right(advances, advances[start] + candidate_width) - 1
                last = bisect_right(ends, max(start + int(not require_whole_words), limit))
            first_char = units[start][0]
            leading_violation = int(start > 0 and first_char in _NO_LINE_START and (
                first_char not in _WORD_PUNCTUATION or not spaces[start - 1]
            ))
            for end_index in range(bisect_right(ends, start), last):
                end = ends[end_index]
                if cell_counts is not None and cell_counts[end] - cell_counts[start] > max_width:
                    break
                if cell_counts is None and advances is None and measure_width("".join(units[start:end])) > max_width:
                    if require_whole_words or end > start + 1:
                        break
                suffix = scores[end]
                if suffix is None:
                    continue
                trailing_violation, word_split, bracket_boundary, is_protected = end_penalties[end]
                violations = leading_violation + trailing_violation
                short_line = int(end < count and end - start <= 2)
                a, b, c, d, e, f = suffix
                if compact:
                    score = (a, b + 1, c + violations, d + word_split, e - bracket_boundary, f + short_line)
                else:
                    score = (a + is_protected, b + violations, c + 1,
                             d + word_split, e - bracket_boundary, f + short_line)
                if record_candidates and not is_protected:
                    candidates[start].append((end, next_starts[end],
                                              (violations, word_split, -int(bracket_boundary), short_line)))
                if best is None or score <= best:
                    best, choices[start] = score, end
            scores[start] = best
        if scores[0] is None or (require_whole_words and scores[0][0]):
            return None
        # The preferred pass can spend extra lines to preserve a word. Keep its
        # selected line count, then compare every arrangement of that length.
        if protected and not compact and not scores[0][0] and (scores[0][1] or scores[0][3]):
            line_count = scores[0][2]
            reachable = [{0}]
            for _ in range(line_count):
                reachable.append({
                    end for start in reachable[-1] if start < count
                    for _, end, _ in candidates[start]
                })
            suffix_scores = {count: (0, 0, 0, 0)}
            exact_choices = []
            for starts in reversed(reachable[:-1]):
                layer_scores = {}
                layer_choices = {}
                for start in starts:
                    if start == count:
                        continue
                    for end, next_start, penalty in candidates[start]:
                        if next_start not in suffix_scores:
                            continue
                        score = tuple(a + b for a, b in zip(penalty, suffix_scores[next_start]))
                        if start not in layer_scores or score <= layer_scores[start]:
                            layer_scores[start] = score
                            layer_choices[start] = (end, next_start)
                suffix_scores = layer_scores
                exact_choices.append(layer_choices)
            start = 0
            for layer in reversed(exact_choices):
                end, next_start = layer[start]
                lines.append("".join(units[start:end]))
                start = next_start
            continue
        start = 0
        while start < count:
            end = choices[start]
            if not spaces[start]:
                lines.append("".join(units[start:end]))
            start = end
    return lines


def _wrap_text_verified(text, measure_width, width, unit_advance, *, compact=False, stroke=0):
    if unit_advance is not None and len(text) >= 160:
        unit_advance = lru_cache(maxsize=None)(unit_advance)
        inner_width = max(1, width - 2 * stroke)
        lines = _wrap_text_measured(
            text, measure_width, width, compact=compact,
            candidate_advance=unit_advance, candidate_width=inner_width + 1,
        )
        verified = []
        for line in lines:
            if line and measure_width(line) > width:
                verified.extend(_visible_wrap_lines(line, inner_width, unit_advance, measure_width))
            else:
                verified.append(line)
        return verified
    return _wrap_text_measured(text, measure_width, width, compact=compact)


def _vertical_glyphs(text):
    return [unit for unit in _GRAPHEME.findall(text) if not unit.isspace()]


def _vertical_columns(
    text, rows, max_columns, *, truncate=False, allow_split=False, require_whole_words=False,
    floor_rows=None,
):
    @lru_cache(maxsize=None)
    def cell_count(line):
        return len(_vertical_glyphs(line))

    if truncate and cell_count(text) > rows * max_columns:
        columns = []
        for line in _visible_wrap_lines(text, rows, lambda unit: int(not unit.isspace()), cell_count):
            columns.append(_vertical_glyphs(line))
            if len(columns) == max_columns:
                break
    else:
        columns = None

    fits_at_floor = None if floor_rows is None else lambda line: cell_count(line) <= floor_rows
    def cells(split_words=False, compact=False):
        lines = _wrap_text_measured(
            text, cell_count,
            rows, split_words=split_words, compact=compact,
            require_whole_words=require_whole_words,
            fits_at_floor=fits_at_floor, count_cells=True,
        )
        return None if lines is None else [_vertical_glyphs(line) for line in lines]

    if columns is None:
        columns = cells()
    if columns is None:
        return None
    if allow_split and len(columns) > max_columns and not truncate:
        columns = cells(split_words=True)
        if len(columns) > max_columns:
            columns = cells(compact=True)
    if truncate:
        columns = columns[:max_columns]
        last = columns[-1]
        if len(last) >= rows:
            last.pop()
        last.append("…")
    return columns


def _ink_box(
    font: ImageFont.FreeTypeFont, text: str, stroke: int,
) -> tuple[int, int, int, int]:
    glyphs, (offset_x, offset_y) = font.getmask2(text, mode="L", stroke_width=stroke, stroke_filled=True)
    left, top, right, bottom = glyphs.getbbox() or (0, 0, 0, 0)
    return left + offset_x, top + offset_y, right + offset_x, bottom + offset_y


def _horizontal_ink_box(font, text, stroke):
    """Reserve horizontal bearings as well as the stroked pixels."""
    left, top, right, bottom = _ink_box(font, text, stroke)
    layout_left, _, layout_right, _ = font.getbbox(text, stroke_width=stroke)
    return min(left, layout_left), top, max(right, layout_right), bottom


def _pillow_line_width(font, text):
    # FreeType's layout box accounts for bearings without rasterizing the line.
    left, _, right, _ = font.getbbox(text)
    return right - left


def _vertical_measurements(get_font):
    @lru_cache(maxsize=None)
    def has_middle_dot(size):
        return _pillow_has_middle_dot(get_font(size))

    @lru_cache(maxsize=None)
    def glyph_box(size, char, stroke):
        return _ink_box(get_font(size), char, stroke)

    return get_font, has_middle_dot, glyph_box


def _vertical_metrics(glyphs, size, stroke, glyph_box):
    boxes = {char: glyph_box(size, char, stroke) for char in glyphs}
    glyph_w = max(right - left for left, _, right, _ in boxes.values())
    glyph_h = max(bottom - top for _, top, _, bottom in boxes.values())
    row_pitch = max(size, glyph_h) + max(1, round(size * 0.10))
    col_pitch = max(size, glyph_w) + max(1, round(size * 0.15))
    return boxes, glyph_w, glyph_h, row_pitch, col_pitch


def _fit_vertical_at_size(
    text: str,
    font_path: str,
    size: int,
    bounds: tuple[int, int, int, int],
    source_glyph_size: float | None,
    min_size: int,
    *,
    allow_split: bool = False,
    ignore_width: bool = False,
    measurements=None,
):
    if not text.strip():
        return None
    x1, y1, x2, y2 = bounds
    box_w, box_h = x2 - x1, y2 - y1
    if measurements is None:
        measurements = _vertical_measurements(lru_cache(maxsize=None)(partial(ImageFont.truetype, font_path)))
    get_font, has_middle_dot, glyph_box = measurements
    stroke = min(3, size // 9)
    value = _display_text(text, lambda: has_middle_dot(size))
    units = _vertical_glyphs(value)
    glyphs = set(units)
    boxes, glyph_w, glyph_h, row_pitch, col_pitch = _vertical_metrics(glyphs, size, stroke, glyph_box)
    if (box_w < glyph_w and not ignore_width) or box_h < glyph_h:
        return None
    rows = 1 + (box_h - glyph_h) // row_pitch
    max_cols = max(1, 1 + (box_w - glyph_w) // col_pitch)
    ink_size = max(glyph_w, glyph_h) - 2 * stroke
    if source_glyph_size is not None and size > min_size and ink_size > source_glyph_size:
        return None
    if not ignore_width and len(units) > rows * max_cols:
        return None
    floor_rows = rows
    if size > min_size:
        floor_value = _display_text(text, lambda: has_middle_dot(min_size))
        floor_glyphs = glyphs if floor_value == value else set(_vertical_glyphs(floor_value))
        _, _, floor_h, floor_pitch, _ = _vertical_metrics(
            floor_glyphs, min_size, min(3, min_size // 9), glyph_box,
        )
        floor_rows = max(0, 1 + (box_h - floor_h) // floor_pitch)
    columns = _vertical_columns(
        value, rows, max_cols, allow_split=allow_split, require_whole_words=size > min_size,
        floor_rows=floor_rows,
    )
    if columns is None:
        return None
    width = glyph_w + (len(columns) - 1) * col_pitch
    # Centering each glyph in a fixed cell keeps the ink extent plus the intervening row advances.
    height = glyph_h + (max(1, max(map(len, columns))) - 1) * row_pitch
    if (width <= box_w or ignore_width) and height <= box_h:
        return get_font(size), stroke, boxes, columns, row_pitch, col_pitch, glyph_w, glyph_h, width, height
    return None


def _vertical_search_start(value, width, height, floor, start, *, square_cells=False):
    # Even zero-ink glyphs advance by at least the font size plus spacing.
    # Square cells in Qt also occupy one full cell at each edge.
    glyph_count = len(_vertical_glyphs(value))
    if "・" in value:
        glyph_count = min(glyph_count, len(_vertical_glyphs(value.replace("・", "·"))))
    low, high = floor, max(floor, start)
    while low < high:
        size = (low + high + 1) // 2
        if square_cells:
            capacity = (height // size) * (width // size)
        else:
            row_pitch = size + max(1, round(size * 0.10))
            col_pitch = size + max(1, round(size * 0.15))
            capacity = (1 + height // row_pitch) * (1 + width // col_pitch)
        if capacity >= glyph_count:
            low = size
        else:
            high = size - 1
    return low


def _find_vertical_fit(text, font_path, bounds, min_size, max_size, source_glyph_size, measurements):
    x1, y1, x2, y2 = bounds
    start = _vertical_search_start(text, x2 - x1, y2 - y1, min_size, max_size)
    for size in range(start, min_size - 1, -1):
        fit = _fit_vertical_at_size(
            text, font_path, size, bounds, source_glyph_size, min_size,
            allow_split=size == min_size, measurements=measurements,
        )
        if fit is not None:
            return fit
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
    measurements=None,
    reserved=None,
) -> bool:
    x1, y1, x2, y2 = bounds
    box_w, box_h = x2 - x1, y2 - y1
    glyphs = _vertical_glyphs(text)
    if not glyphs:
        return False
    if box_w <= 0 or box_h <= 0:
        return True

    if measurements is None:
        measurements = _vertical_measurements(lru_cache(maxsize=None)(partial(ImageFont.truetype, font_path)))
    get_font, has_middle_dot, glyph_box = measurements
    best = _find_vertical_fit(text, font_path, bounds, min_size, max_size, source_glyph_size, measurements)

    if best is None:
        if allow_below_floor and min_size > 1:
            return _draw_vertical_text(
                draw, text, font_path, bounds, center, 1, min_size - 1,
                source_glyph_size, fg_color, stroke_color, rtl, allow_below_floor=True, measurements=measurements, reserved=reserved,
            )
        if allow_below_floor:
            best = _fit_vertical_at_size(
                text, font_path, 1, bounds, None, 1, allow_split=True, ignore_width=True, measurements=measurements,
            )
            if best is None:
                return False
    if best is None:
        # Keep the floor font size and clip cleanly inside bounds with an ellipsis when it fits.
        font = get_font(min_size)
        stroke = min(3, min_size // 9)
        ellipsis = "…"
        value = _display_text(text, lambda: has_middle_dot(min_size))
        boxes, glyph_w, glyph_h, row_pitch, col_pitch = _vertical_metrics(
            set(_vertical_glyphs(value)) | {ellipsis}, min_size, stroke, glyph_box,
        )
        max_rows = 0 if box_h < glyph_h else 1 + (box_h - glyph_h) // row_pitch
        max_cols = 0 if box_w < glyph_w else 1 + (box_w - glyph_w) // col_pitch
        max_chars = max_rows * max_cols
        cx, cy = center
        if max_chars >= 1:
            columns = _vertical_columns(value, max_rows, max_cols, truncate=True)
            width = glyph_w + (len(columns) - 1) * col_pitch
            height = glyph_h + (max(1, max(map(len, columns))) - 1) * row_pitch
            left = max(x1, min(round(cx - width / 2), x2 - width))
            top = max(y1, min(round(cy - height / 2), y2 - height))
            if reserved is not None:
                reserved.append((left, top, left + width, top + height))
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
                if reserved is not None:
                    reserved.append((left, top, left + ew, top + eh))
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
                text, font_path, compact_size, bounds, source_glyph_size, min_size, measurements=measurements,
            )
            if compact is not None and len(compact[3]) < column_count:
                best = compact

    font, stroke, boxes, columns, row_pitch, col_pitch, glyph_w, glyph_h, width, height = best
    cx, cy = center
    left = max(x1, min(round(cx - width / 2), x2 - width))
    top = max(y1, min(round(cy - height / 2), y2 - height))
    if reserved is not None:
        reserved.append((left, top, left + width, top + height))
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
            # This line becomes the ellipsized tail; no later line can be retained.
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
        units = _GRAPHEME.findall(raw_last)
        for end in range(len(units), -1, -1):
            prefix = "".join(units[:end]).rstrip()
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


def _estimate_horizontal_size(start, floor, box_width, box_height, text, measure_advance):
    # Approximate paragraph area from its shaped advance and one em of height.
    if start - floor < 8:
        return start
    advance = sum(measure_advance(start, line) for line in text.splitlines() if line)
    if advance <= 0:
        return start
    estimate = int(math.sqrt(box_width * box_height * start / advance))
    return max(floor + 1, min(start, estimate))


@dataclass(frozen=True)
class GroupStart:
    ink_size: int
    size: int
    target: float


@dataclass
class _SourceGroup:
    indices: list[int]
    heights: list[float]
    bottom: float
    left: float
    right: float
    height: float
    low: tuple[int, ...]
    high: tuple[int, ...]
    row_left: float
    skipped: float | None = None
    closed: bool = False


def _grow_to_source_width(size, height_limit, reference, width, advance):
    if reference and len(reference) <= width:
        for candidate in range(size + 1, height_limit + 1):
            if advance(candidate, reference) > width:
                break
            size = candidate
    return size


@lru_cache(maxsize=1)
def _reference_font():
    try:
        return ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 100)
    except OSError:
        return None


@lru_cache(maxsize=1)
def _missing_mask(font):
    return bytes(font.getmask(chr(0x10ffff)))


@lru_cache(maxsize=2048)
def _reference_bounds(char):
    font = _reference_font()
    if font is None:
        return None
    if not char.isascii() and bytes(font.getmask(char)) == _missing_mask(font):
        return None
    _, top, _, bottom = font.getbbox(char)
    return top, bottom


@lru_cache(maxsize=512)
def _reference_height(text):
    # Ascender correction applies to scripts with letter case.
    letters = [c for c in text if c.isalpha()]
    if sum(c.lower() != c.upper() for c in letters) * 2 <= len(letters):
        return 0
    bounds = [_reference_bounds(c) for c in set(text) if not c.isspace()]
    if not bounds or None in bounds:
        return 0
    height = max(b for _, b in bounds) - min(t for t, _ in bounds)
    return height


# Fixed script samples keep short translations and acronyms from changing size.
_GROUP_SAMPLES = {
    language: sample
    for sample, languages in (
        ("가나다한글", "한국어"), ("あ日本語", "일본어"), ("中文漢字", "중국어 (간체)|중국어 (번체)"),
        ("العربية", "Arabic|Persian|Urdu|Pashto|Sindhi|Uyghur"), ("עברית", "Hebrew|Yiddish"),
        ("Другое", "Russian|Ukrainian|Bulgarian|Kazakh|Kyrgyz|Macedonian|Mongolian|Serbian|Tajik|Tatar"),
        ("Ελληνικά", "Greek"), ("Հայերեն", "Armenian"), ("ქართული", "Georgian"),
        ("हिन्दी", "Hindi|Marathi|Nepali"), ("বাংলা", "Bengali"), ("မြန်မာ", "Burmese"),
        ("ภาษาไทย", "Thai"), ("ગુજરાતી", "Gujarati"), ("ಕನ್ನಡ", "Kannada"),
        ("ខ្មែរ", "Khmer"), ("ພາສາລາວ", "Lao"), ("മലയാളം", "Malayalam"),
        ("ଓଡ଼ିଆ", "Odia"), ("ਪੰਜਾਬੀ", "Punjabi"), ("සිංහල", "Sinhala"),
        ("தமிழ்", "Tamil"), ("తెలుగు", "Telugu"), ("བོད་ཡིག", "Tibetan"), ("አማርኛ", "Amharic"),
    )
    for language in languages.split("|")
}


@lru_cache(maxsize=2048)
def _reference_advance(char):
    font = _reference_font()
    return font.getlength(char) if font is not None and char not in "\r\n" else 0


def group_starts(
    blocks: list[RenderedBlock], dpr: float, output_scale: float,
    measure_ink: Callable[[int, str], int], advance: Callable[[int, str], float],
) -> dict[int, GroupStart]:
    # OCR coordinates are physical. Compare in logical pixels, then size
    # fonts in the painter's units (Qt logical, Pillow physical).
    @lru_cache(maxsize=None)
    def width_size(index):
        block = blocks[index]
        if not _reference_height(block.source_text):
            return 0
        width = sum(map(_reference_advance, "".join(block.source_text.splitlines())))
        return sum(r.bounds[2] - r.bounds[0] for r in block.source_layout.rows) / width if width else 0

    @lru_cache(maxsize=None)
    def cell_width(index):
        block = blocks[index]
        return sum(r.bounds[2] - r.bounds[0] for r in block.source_layout.rows) / max(1, len("".join(block.source_text.splitlines())))

    def size_boundary(group, i, heights, same_row):
        # An isolated height error can be skipped. A heading ends the column.
        h = group.height
        current = median(heights)
        combined = group.heights + heights
        spread = max(combined) - min(combined) > .13 * median(combined)
        if not spread and current < 1.05 * h:
            return None
        width = width_size(i)
        widths = list(map(width_size, group.indices))
        typical = median(widths)
        if not width or not typical:
            # Without a shared reference compare both sides in raw ink.
            raw = [r.median_ink_height for j in (*group.indices, i)
                   for r in blocks[j].source_layout.rows]
            return "skip" if spread and max(raw) - min(raw) > .13 * median(raw) else None
        if same_row:
            return None
        cells = list(map(cell_width, group.indices))
        cell = median(cells)
        if cell and max(cells) - min(cells) < .08 * cell:
            widths, width, typical = cells, cell_width(i), cell
        if (current >= 1.05 * h and width >= 1.05 * typical and width > max(widths)
                or current < .95 * h and width < .89 * typical):
            return "heading"
        if max(current, h) > 1.30 * min(current, h):
            return "skip"
        return None

    full_height = _reference_height("Hg")
    candidates = []
    for i, block in enumerate(blocks):
        source = block.source_layout
        if (not block.group_language or block.vertical or block.widen_horizontal
                or block.preserve_source or not block.translated_text.strip()
                or not source or not source.rows):
            continue
        lines = block.source_text.splitlines()
        reference = _reference_height(block.source_text)
        if not reference:
            heights = [row.median_ink_height / dpr for row in source.rows]
        elif len(lines) == len(source.rows):
            heights = [row.median_ink_height / dpr * full_height / (_reference_height(line) or full_height)
                       for row, line in zip(source.rows, lines)]
        else:
            # For joined OCR lines use the upper quartile. A single noisy
            # tall row should not set the size of a long paragraph.
            raw = sorted(row.median_ink_height for row in source.rows)
            height = raw[math.ceil(.75 * len(raw)) - 1]
            heights = [height / dpr * full_height / reference] * len(source.rows)
        left, _, right, _ = source.bounds
        candidates.append((-source.rows[-1].center_y / dpr, left / dpr, i,
                           right / dpr, -source.rows[0].center_y / dpr, heights))

    groups: list[_SourceGroup] = []
    # Start with the body, so a heading cannot claim its first line.
    # Sort fragments within a narrow band by x despite OCR baseline jitter.
    candidates.sort()
    first = 0
    while first < len(candidates):
        y, _, _, _, _, hs = candidates[first]
        end = first + 1
        while end < len(candidates) and candidates[end][0] - y <= .25 * hs[0]:
            end += 1
        candidates[first:end] = sorted(candidates[first:end], key=lambda item: -item[1])
        first = end
    for top, left, i, right, bottom, heights in candidates:
        block = blocks[i]
        color = tuple(map(int, (*block.fg_rgb, *block.bg_rgb)))
        # Normalize brightness while retaining hue and contrast polarity.
        fg, bg = color[:3], color[3:]
        base = min(fg) if sum(fg) < sum(bg) else max(fg) - 255
        color = tuple(c - base for c in fg) + bg
        for group in reversed(groups):
            if group.closed:
                continue
            h = group.height
            limit = (3.1 if _reference_height(block.source_text) else 2.2) * h
            if top - group.bottom > limit and (
                    group.skipped is None or top - group.skipped > limit):
                continue
            # Visit the body before its list marker. Keep the wider column
            # as the anchor when extending a row to the left.
            row_height = max(group.heights[-1], heights[-1])
            same_row = abs(top - group.bottom) <= .25 * row_height and 0 <= group.row_left - right <= row_height
            if not same_row and abs(left - group.left) > h:
                overlap = min(right, group.right) - max(left, group.left)
                if overlap < .7 * min(right - left, group.right - group.left):
                    continue
            boundary = size_boundary(group, i, heights, same_row)
            if boundary == "heading" or any(
                    c < hi - 45 or c > lo + 45
                    for c, lo, hi in zip(bg, group.low[3:], group.high[3:])):
                group.closed = True
                continue
            color_differs = any(c < hi - 45 or c > lo + 45
                                for c, lo, hi in zip(color[:3], group.low, group.high))
            if color_differs or boundary == "skip":
                if group.skipped is None and not same_row:
                    group.skipped = top
                continue
            group.skipped = None
            group.indices.append(i)
            group.heights.extend(heights)
            group.height = median(group.heights)
            group.bottom = max(group.bottom, bottom)
            if same_row and right - left > group.right - group.left:
                group.left, group.right = left, right
            group.row_left = left
            group.low = tuple(map(min, group.low, color))
            group.high = tuple(map(max, group.high, color))
            break
        else:
            groups.append(_SourceGroup([i], heights, bottom, left, right, median(heights), color, color, left))

    starts = {}
    floor = math.ceil(MIN_LOGICAL_FONT_SIZE * output_scale)
    for group in groups:
        indices = group.indices
        if len(indices) < 2 or len(group.heights) < 3:
            continue
        target = round(group.height * 2) / 2 * output_scale
        language = blocks[indices[0]].group_language
        sample = _GROUP_SAMPLES.get(language, "Hg")
        ink = _resolve_start_font_size(sample, target, floor, measure_ink)
        size = ink
        # Use one representative source width per character, never translation length.
        refs = []
        for i in indices:
            block = blocks[i]
            if block.match_source_width:
                ref = " ".join(block.source_text.splitlines()).strip()
                width = sum(r.bounds[2] - r.bounds[0] for r in block.source_layout.rows) * output_scale / dpr
                if ref and len(ref) <= width:
                    refs.append((width / len(ref), width, ref))
        if refs:
            _, width, ref = sorted(refs)[len(refs) // 2]
            # Preserve the pre-group width allowance even when descenders
            # extend slightly below the reference g.
            raw = median(r.median_ink_height for i in indices for r in blocks[i].source_layout.rows)
            limit = round(1.2 * max(target, raw * output_scale / dpr))
            size = _grow_to_source_width(ink, limit, ref, width, advance)
        start = GroupStart(ink, size, target)
        for i in indices:
            starts[i] = start
    return starts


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
    measure_advance: Callable[[int, str], float],
    measure_line: Callable[[int, str, int], tuple[int, int, int, int]],
    min_floor: int | None = None,
    display_text: Callable[[int, str], str] = lambda _size, text: text,
    measure_width: Callable[[int, str, int], float] | None = None,
    measure_unit_advance: Callable[[int, str], float] | None = None,
    width_reference: str = "",
    group_start: GroupStart | None = None,
    expanding: bool = False,
    horizontal_only: bool = False,
) -> HorizontalTextLayout:
    """Place horizontal text inside a fixed box following the stage-2 layout policy."""
    text = text.strip()
    x1, y1, x2, y2 = box
    box_w, box_h = x2 - x1, y2 - y1
    base_floor = max(1, min_floor if min_floor is not None else (
        MIN_LOGICAL_FONT_SIZE if auto or widen_horizontal else MIN_MANUAL_FONT_SIZE))
    floor = base_floor if (auto or widen_horizontal) else max(base_floor, min_size)
    if box_w <= 0 or box_h <= 0:
        return HorizontalTextLayout(floor, stroke_for_size(floor), (), truncated=bool(text.strip()))

    if not auto or widen_horizontal or not source or not source.rows:
        group_start = None
    if group_start is not None:
        start_size = group_start.size
    elif auto and source is not None:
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

    ink_start = group_start.ink_size if group_start else start_size
    wrap_width = box_w
    if auto and group_start is None and width_reference and source_rows:
        # Compare the same source string in both fonts, so a shorter
        # translation alone cannot cause enlargement.
        widths = [row.bounds[2] - row.bounds[0] for row in source_rows]
        # Bound growth by source ink, independent of OCR padding and row pitch.
        height_limit = round(1.2 * target_ink)
        wrap_width = min(box_w, max(widths))
        reference = " ".join(width_reference.splitlines()).strip()
        start_size = _grow_to_source_width(ink_start, height_limit, reference, sum(widths), measure_advance)

    def fit(boxes, size):
        if size > ink_start and len(boxes) > len(source_rows):
            return None
        # Group growth was already capped using representative source ink.
        if group_start is None and size > ink_start:
            if any(b[2] - b[0] > wrap_width or b[3] - b[1] > height_limit for b in boxes):
                return None
        if any(b[2] - b[0] > box_w for b in boxes):
            return None
        heights = [b[3] - b[1] for b in boxes]
        return _place_lines_vertically(heights, y1, y2, cy, size, source_rows, source_pitch)

    floor_stroke = stroke_for_size(floor)

    if measure_width is None:
        @lru_cache(maxsize=None)
        def measure_width(size, line, stroke):
            return measure_advance(size, line) + 2 * stroke if line else 0

    def fits_at_floor(word):
        return measure_width(floor, display_text(floor, word), floor_stroke) <= box_w

    use_prefix = measure_unit_advance is not None and len(text) >= 160

    def truncate_visible_prefix():
        lines, boxes = [], []
        used_height = -MIN_LINE_GAP
        for line in _visible_wrap_lines(
            display_text(floor, text), max(1, box_w - 2 * floor_stroke),
            lambda unit: measure_unit_advance(floor, unit),
            lambda line: measure_width(floor, line, floor_stroke),
        ):
            bounds = measure_line(floor, line, floor_stroke)
            used_height += bounds[3] - bounds[1] + MIN_LINE_GAP
            if used_height > box_h:
                break
            lines.append(line)
            boxes.append(bounds)
            if bounds[2] - bounds[0] > box_w:
                break
        return _truncate_lines_at_floor(lines, boxes, box, cy, floor, floor_stroke,
                                        source, source_rows, widen_horizontal,
                                        horizontal_alignment, measure_line)

    if use_prefix:
        floor_text = display_text(floor, text)
        # Ignore discardable whitespace and leave a wide margin for changes
        # in shaping and line ink height before skipping the size search.
        units = _GRAPHEME.findall(floor_text)
        advance = sum(measure_unit_advance(floor, unit) for unit in units if not unit.isspace())
        sample = "".join(unit for unit in units if not unit.isspace())[:32]
        height = measure_ink_height(floor, sample)
        if advance * (height + MIN_LINE_GAP) > 1.75 * box_w * box_h:
            return truncate_visible_prefix()

    def fit_at_size(size):
        line_width = wrap_width if size > ink_start else box_w
        stroke = stroke_for_size(size)
        value = display_text(size, text)
        attempts = ((False, False), (True, False), (True, True)) if size == floor else ((False, False),)
        preferred = None
        for split_words, compact in attempts:
            lines = _wrap_text_measured(value, lambda line: measure_width(size, line, stroke), line_width,
                                        split_words=split_words, compact=compact,
                                        require_whole_words=size > floor, fits_at_floor=fits_at_floor,
                                        candidate_advance=(lambda unit: measure_unit_advance(size, unit))
                                        if use_prefix or (expanding and measure_unit_advance) else None,
                                        candidate_width=line_width - 2 * stroke + 1)
            if lines is None:
                break
            boxes = []
            used_height = -MIN_LINE_GAP
            for line in lines:
                bounds = measure_line(size, line, stroke)
                boxes.append(bounds)
                used_height += bounds[3] - bounds[1] + MIN_LINE_GAP
                if used_height > box_h or bounds[2] - bounds[0] > box_w:
                    break
            tops = fit(boxes, size) if len(boxes) == len(lines) else None
            if tops is not None:
                positioned = _position_lines(lines, boxes, tops, box, stroke, source,
                                             widen_horizontal, horizontal_alignment)
                return HorizontalTextLayout(size, stroke, positioned, truncated=False), preferred
            if not split_words:
                preferred = lines, boxes
        return None, preferred

    if horizontal_only:
        layout, _ = fit_at_size(start_size)
        return layout or HorizontalTextLayout(start_size, stroke_for_size(start_size), (), True)

    probe = _estimate_horizontal_size(start_size, floor, box_w, box_h, text, measure_advance)
    estimated_fit = fit_at_size(probe)[0] if probe < start_size else None
    # Fit is not monotone across sizes. Verify every size above a successful
    # probe, including sizes that an area estimate would have ruled out.
    for size in range(start_size, floor, -1):
        if size == probe and probe < start_size:
            if estimated_fit is not None:
                return estimated_fit
            continue
        layout, _ = fit_at_size(size)
        if layout is not None:
            return layout

    layout, preferred = fit_at_size(floor)
    if layout is not None:
        return layout
    if preferred is None:
        return truncate_visible_prefix()
    lines, boxes = preferred
    return _truncate_lines_at_floor(lines, boxes, box, cy, floor, floor_stroke,
                                    source, source_rows, widen_horizontal,
                                    horizontal_alignment, measure_line)


def _cached_horizontal(block, box, options, font_key, layout_fn):
    key = (font_key, block.translated_text, box, options['auto'], options['min_size'],
           options['max_size'], options['source'], options.get('group_start'),
           options.get('width_reference'), options['fallback_start_size'],
           options['horizontal_alignment'], options['stroke_for_size'](12))
    cache = block._layout_cache
    initial = cache.get('initial')
    if initial is None or cache.get('key') != key:
        initial = layout_fn(block.translated_text, box, **options)
        cache.clear()
        cache.update(initial=initial, key=key)
    return initial


def _free_axis(anchor, screen, obstacles, axis, gap, fixed_left=False):
    """Grow one axis. A pair of competing edges shares the gap symmetrically."""
    cross = 1 - axis
    lo, hi = anchor[axis], anchor[axis + 2]
    start, end = screen[axis], screen[axis + 2]
    for rect, wants_before, wants_after in obstacles:
        if rect[cross] >= anchor[cross + 2] or rect[cross + 2] <= anchor[cross]:
            continue
        a, b = rect[axis], rect[axis + 2]
        if b <= lo:
            start = max(start, (lo + b + gap + 1) // 2 if wants_after else b + gap)
        elif a >= hi:
            end = min(end, (hi + a - gap) // 2 if wants_before else a - gap)
        else:
            # Never enlarge an existing intersection along this axis.
            if a < lo:
                start = lo
            if b > hi:
                end = hi
    result = list(anchor)
    result[axis] = lo if fixed_left else min(lo, start)
    result[axis + 2] = max(hi, end)
    return tuple(result)


def _ink_bounds(layout, anchor):
    if not layout.lines:
        return anchor
    return (min(l.x for l in layout.lines), min(l.y for l in layout.lines),
            max(l.x + l.ink_box[2] - l.ink_box[0] for l in layout.lines),
            max(l.y + l.ink_box[3] - l.ink_box[1] for l in layout.lines))


def _least_overlap(layout, bounds, obstacles, fixed_left):
    if not layout.lines:
        return layout
    x, y, r, b = _ink_bounds(layout, bounds)
    xs, ys = {0}, {0}
    for left, top, right, bottom in obstacles:
        if left < r and right > x and top < b and bottom > y:
            if not fixed_left:
                xs.update((left - r, right - x))
            ys.update((top - b, bottom - y))

    def offsets(values, low, high):
        return sorted({max(low, min(high, v)) for v in values}, key=lambda v: (abs(v), v))[:4]

    def score(move):
        dx, dy = move
        area = sum(max(0, min(r + dx, c) - max(x + dx, a)) *
                   max(0, min(b + dy, d) - max(y + dy, t)) for a, t, c, d in obstacles)
        return area, abs(dx) + abs(dy)

    dx, dy = min(((u, v) for u in offsets(xs, bounds[0] - x, bounds[2] - r)
                  for v in offsets(ys, bounds[1] - y, bounds[3] - b)), key=score)
    return replace(layout, lines=tuple(replace(l, x=l.x + dx, y=l.y + dy) for l in layout.lines))


def layout_overflow_horizontal(blocks, pending, screen, *, canvas=None, divisor=1, gap=2, reserved=()):
    """Plan only failed regular boxes, in output pixels. Never mutate OCR coordinates."""
    if not pending:
        return {}
    originals = {}
    protected = []
    occupied = list(reserved)
    for i, block in enumerate(blocks):
        x, y, r, b = (round(v / divisor) for v in block.xyxy)
        rect = x, y, max(x + 1, r), max(y + 1, b)
        originals[i] = rect
        if block.preserve_source:
            protected.append(rect)
        if block.display_bounds:
            occupied.append(tuple(round(v / divisor) for v in block.display_bounds))

    anchors, fixed, starts, limits = {}, {}, {}, {}
    for i, opts in pending.items():
        x, y, r, b = originals[i]
        # Choose the monitor using the centre of the canvas-clipped source.
        left, top, right, bottom = canvas if canvas is not None else screen
        x, y, r, b = max(x, left), max(y, top), min(r, right), min(b, bottom)
        if x >= r or y >= b:
            continue
        limit = canvas
        if (screen[0] <= (x + r) / 2 < screen[2]
                and screen[1] <= (y + b) / 2 < screen[3]):
            limit = screen
            x, y, r, b = max(x, screen[0]), max(y, screen[1]), min(r, screen[2]), min(b, screen[3])
        anchor = x, y, r, b
        limits[i] = limit
        anchors[i] = anchor
        source = opts['source']
        fixed[i] = bool(source and source.left_aligned)
        floor = opts['min_size']
        group = opts.get('group_start')
        cache = blocks[i]._layout_cache
        if 'start' in cache:
            starts[i] = cache['start']
            continue
        target = _target_source_ink_height(source) if source else None
        size = group.size if group else (_resolve_start_font_size(
            blocks[i].translated_text, target, floor, opts['measure_ink_height'])
            if target else opts['fallback_start_size'] if opts['auto'] else opts['max_size'])
        starts[i] = max(floor, size if opts['auto'] else min(size, opts['max_size']))

        if 'key' in cache:
            cache['start'] = starts[i]

    def attempt(i, bounds, start, floor, *, horizontal_only=False):
        cache = blocks[i]._layout_cache
        key = anchors[i], bounds, start, floor, horizontal_only
        if key in cache:
            return cache[key]
        opts = pending[i].copy()
        opts.update(auto=False, min_size=floor, max_size=start, min_floor=floor,
                    width_reference='', group_start=None, expanding=True, horizontal_only=horizontal_only)
        if opts['source'] is None:
            opts['source'] = SourceLayout(anchors[i], start, False)
        layout = layout_horizontal_text(blocks[i].translated_text, bounds, **opts)
        if 'key' in cache:
            if len(cache) >= 8:
                del cache[next(k for k in cache if isinstance(k, tuple))]
            cache[key] = layout
        return layout

    order = sorted(anchors, key=lambda i: (anchors[i][1], anchors[i], blocks[i].source_text,
                                           blocks[i].translated_text, repr(blocks[i].source_layout)))
    results, wide, failed = {}, {}, []
    for i in order:
        obstacles = [(rect, j in anchors and not fixed[j], j in anchors)
                     for j, rect in originals.items() if j != i]
        obstacles.extend((rect, False, False) for rect in occupied)
        wide[i] = _free_axis(anchors[i], limits[i], obstacles, 0, gap, fixed[i])
        layout = attempt(i, wide[i], starts[i], pending[i]['min_size'], horizontal_only=True)
        if not layout.truncated:
            results[i] = wide[i], layout
            occupied.append(_ink_bounds(layout, wide[i]))
        else:
            failed.append(i)

    remaining = []
    for i in failed:
        obstacles = [(rect, False, False) for j, rect in originals.items() if j != i]
        obstacles.extend((wide[j], True, True) for j in failed if j != i)
        obstacles.extend((rect, False, False) for rect in occupied)
        bounds = _free_axis(wide[i], limits[i], obstacles, 1, gap)
        layout = attempt(i, bounds, starts[i], pending[i]['min_size'])
        if layout.truncated:
            remaining.append(i)
        else:
            results[i] = bounds, layout
            occupied.append(_ink_bounds(layout, bounds))

    for i in remaining:
        floor = pending[i]['min_size']
        barriers = [(rect, False, False) for rect in protected]
        fixed_left = fixed[i]
        while True:
            candidates = []
            for axis in (0, 1):
                bounds = anchors[i]
                for direction in (axis, 1 - axis):
                    bounds = _free_axis(bounds, limits[i], barriers, direction, gap,
                                        direction == 0 and fixed_left)
                if candidates and bounds == candidates[0][0]:
                    break
                layout = attempt(i, bounds, floor, floor)
                candidates.append((bounds, layout))
                if not layout.truncated:
                    break
            bounds, layout = max(candidates, key=lambda item: (
                not item[1].truncated, sum(len(line.text) for line in item[1].lines)))
            if layout.lines or not fixed_left:
                break
            # Restart from the anchor so a distant row cannot block widening.
            fixed_left = False
        others = [rect for j, rect in originals.items() if j != i] + occupied
        layout = _least_overlap(layout, bounds, others, fixed_left)
        results[i] = bounds, layout
        occupied.append(_ink_bounds(layout, bounds))
    return results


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
    floor_font = ImageFont.truetype(font_path, min_size)
    floor_stroke = min(3, min_size // 9)

    @lru_cache(maxsize=None)
    def fits_at_floor(word):
        word = _display_text(word, lambda: _pillow_has_middle_dot(floor_font))
        return _pillow_line_width(floor_font, word) + 2 * floor_stroke <= box_w

    for size in range(max_size, min_size - 1, -1):
        font = floor_font if size == min_size else ImageFont.truetype(font_path, size)
        stroke = min(3, size // 9)
        value = _display_text(text, lambda: _pillow_has_middle_dot(font))

        @lru_cache(maxsize=None)
        def measure(line):
            return _pillow_line_width(font, line) + 2 * stroke if line else 0

        gap = max(1, round(size * 0.18))
        unit_advance = lru_cache(maxsize=None)(font.getlength) if len(value) >= 160 else None
        attempts = ((False, False), (True, False), (True, True)) if size == min_size else ((False, False),)
        for split_words, compact in attempts:
            lines = _wrap_text_measured(
                value, measure, box_w, fits_at_floor=fits_at_floor,
                split_words=split_words, compact=compact, require_whole_words=size > min_size,
                candidate_advance=unit_advance, candidate_width=box_w - 2 * stroke + 1,
            )
            if lines is None:
                break
            boxes = [_horizontal_ink_box(font, line, stroke) for line in lines]
            heights = [bottom - top for _, top, _, bottom in boxes]
            total_h = sum(heights) + gap * (len(lines) - 1)
            max_width = max(right - left for left, _, right, _ in boxes)
            matches_source = source_glyph_size is None or max(heights) - 2 * stroke <= source_glyph_size
            if total_h <= box_h and max_width <= box_w and matches_source:
                return font, lines, boxes, gap
    return None



def parse_text_color(value: str) -> tuple[int, int, int] | None:
    if not isinstance(value, str) or len(value) != 7 or not value.startswith("#"):
        return None
    try:
        return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))
    except ValueError:
        return None


def _brightness(rgb):
    return (299 * int(rgb[0]) + 587 * int(rgb[1]) + 114 * int(rgb[2])) / 1000


def can_skip_outline(color, *, background=None, restored=None):
    """Require contrast even at the least favorable end of the brightness range."""
    if restored is not None:
        if restored.size < 16 * 3:
            return False
        # Full range also bounds P90-P10 and catches even a one-pixel border.
        low, high, _, _ = cv2.minMaxLoc(cv2.cvtColor(restored, cv2.COLOR_BGR2GRAY))
        if high - low > 24:
            return False
    elif background is not None:
        low = high = _brightness(background)
    else:
        return False
    ink = _brightness(color)
    return low - ink >= 120 or ink - high >= 120


def contrast_outline(color: tuple[int, int, int]) -> tuple[int, int, int]:
    luminance = sum(c * k for c, k in zip(color, (0.299, 0.587, 0.114)))
    return (15, 15, 20) if luminance >= 128 else (255, 255, 255)


def _choose_text_colors(
    fg_rgb: tuple[int, int, int],
    bg_rgb: tuple[int, int, int],
    inpainted_patch_bgr: np.ndarray,
    local_xyxy: tuple[int, int, int, int],
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Choose crisp foreground & outline colors based on actual inpainted background."""
    x1, y1, x2, y2 = local_xyxy
    crop = inpainted_patch_bgr[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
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
    if text_mask is not None and text_mask.shape[:2] == (h, w):
        alpha_mask = (text_mask > 0).astype(np.uint8)
        alpha_mask *= 255
    else:
        alpha_mask = np.zeros((h, w), dtype=np.uint8)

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
    np.maximum(alpha_mask, feathered, out=alpha_mask)

    rgba = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGBA)
    rgba[..., 3] = alpha_mask
    pil_rgba = Image.fromarray(rgba, mode="RGBA")
    draw = ImageDraw.Draw(pil_rgba)
    font_cache: dict[int, ImageFont.FreeTypeFont] = {}

    def _get_font(size: int) -> ImageFont.FreeTypeFont:
        font = font_cache.get(size)
        if font is None:
            font = ImageFont.truetype(resolved_font, size)
            font_cache[size] = font
        return font

    vertical_measurements = _vertical_measurements(_get_font)
    _, vertical_has_middle_dot, vertical_glyph_box = vertical_measurements

    @lru_cache(maxsize=None)
    def measure_width(size, line, stroke):
        return _pillow_line_width(_get_font(size), line) + 2 * stroke if line else 0

    @lru_cache(maxsize=None)
    def measure_unit_advance(size, unit):
        return _get_font(size).getlength(unit)

    @lru_cache(maxsize=None)
    def measure_line(size, line, stroke):
        return _horizontal_ink_box(_get_font(size), line, stroke)

    @lru_cache(maxsize=None)
    def expanded_line(size, line, stroke):
        # FreeType includes bearings and stroke in this box. Avoid rasterizing every
        # candidate a second time while exploring neighbouring space.
        return _get_font(size).getbbox(line, stroke_width=stroke)

    @lru_cache(maxsize=None)
    def has_middle_dot(size):
        return _pillow_has_middle_dot(_get_font(size))

    # Convert logical font floor and configured sizes to physical capture pixels once.
    scale = float(dpr) if dpr and dpr > 0 else 1.0
    floor_px = max(1, math.ceil(MIN_LOGICAL_FONT_SIZE * scale))
    manual_floor = math.ceil(MIN_MANUAL_FONT_SIZE * scale)
    scaled_min_font = max(manual_floor, math.ceil(min_font_size * scale))
    scaled_max_font = max(1, round(max_font_size * scale))

    @lru_cache(maxsize=None)
    def group_ink(size, sample):
        bounds = _ink_box(_get_font(size), sample, 0)
        return bounds[3] - bounds[1]

    starts = group_starts(
        blocks, scale, scale, group_ink, lambda sz, s: _pillow_line_width(_get_font(sz), s),
    ) if auto_font_size else {}
    pending, colors, reserved = {}, {}, []

    def paint_horizontal(hlayout, bounds, blk, fg_color, stroke_color, *, planned=False):
        x1, y1, x2, y2 = bounds
        source = blk.source_layout
        font = _get_font(hlayout.font_size)
        # Center the visible pixels, then constrain the drawing origin by the
        # full measured bounds so bearings cannot extend beyond the box.
        ink_lines = hlayout.lines if planned else _position_lines(
            [line.text for line in hlayout.lines],
            [_ink_box(font, line.text, hlayout.stroke) for line in hlayout.lines],
            [line.y for line in hlayout.lines],
            (x1, y1, x2, y2), hlayout.stroke, source, blk.widen_horizontal, blk.horizontal_alignment,
        )
        for placed, fitted in zip(ink_lines, hlayout.lines):
            bx1, by1, _, _ = placed.ink_box
            fit_left, _, fit_right, _ = fitted.ink_box
            draw_x = max(x1 - fit_left, min(placed.x - bx1, x2 - fit_right))
            draw.text(
                (draw_x, placed.y - by1),
                placed.text,
                font=font,
                fill=(*fg_color, 255),
                stroke_width=hlayout.stroke,
                stroke_fill=(*stroke_color, 255),
            )

    expanded_blocks = {}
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
        vert_floor = floor_px if (auto_font_size or blk.widen_horizontal) else scaled_min_font
        if glyph_size is None:
            min_size = vert_floor
            max_size = max(vert_floor, scaled_max_font)
        else:
            min_size = vert_floor
            max_size = max(vert_floor, round(glyph_size * 2))

        fg_color, stroke_color = _choose_text_colors(
            blk.fg_rgb, blk.bg_rgb, inpainted_bgr, (x1, y1, x2, y2)
        )
        if blk.custom_color is not None or blk.preserve_color:
            fg_color = blk.custom_color if blk.custom_color is not None else blk.fg_rgb
            stroke_color = contrast_outline(fg_color)
        if blk.display_bounds is not None:
            dx1, dy1, dx2, dy2 = blk.display_bounds
            x1, y1, x2, y2 = max(0, dx1), max(0, dy1), min(w, dx2), min(h, dy2)
        if blk.widen_horizontal and visible_bounds is not None:
            vx1, vy1, vx2, vy2 = visible_bounds
            x1, y1, x2, y2 = max(x1, vx1), max(y1, vy1), min(x2, vx2), min(y2, vy2)
            if x1 >= x2 or y1 >= y2:
                continue
        overflow_mode = allow_overflow and not blk.widen_horizontal
        plan_horizontal = overflow_mode and not blk.vertical and blk.display_bounds is None
        if index in expanded_indices and not plan_horizontal:
            blk.truncated = True
            left, top, right, bottom = blk.xyxy
            anchor = (max(0, left), max(0, top), min(w, right), min(h, bottom))
            if anchor[0] < anchor[2] and anchor[1] < anchor[3]:
                expanded_blocks[index] = blk, anchor, _get_font(min_size), fg_color, stroke_color
            continue
        if overflow_mode and blk.vertical:
            # Keep the preferred size and give the text room along its writing direction.
            min_size = max_size = max(1, round(glyph_size)) if glyph_size is not None else scaled_max_font
            if not auto_font_size and min_font_size < MIN_LOGICAL_FONT_SIZE:
                min_size = scaled_min_font
                max_size = max(min_size, max_size)
            glyph_size = None
            height = min(h, max(y2 - y1, max_size * 4))
            y1 = max(0, min(round(cy - height / 2), h - height))
            y2 = y1 + height
            x1, x2 = 0, w
            if _fit_vertical_at_size(
                blk.translated_text, resolved_font, max_size, (x1, y1, x2, y2),
                None, max_size, allow_split=True, measurements=vertical_measurements,
            ) is None:
                y1, y2 = 0, h
        if blk.vertical:
            blk.truncated = _draw_vertical_text(
                draw, blk.translated_text, resolved_font, (x1, y1, x2, y2),
                (cx, cy), min_size, max_size, glyph_size, fg_color, stroke_color,
                blk.vertical_rtl, allow_below_floor=overflow_mode and (auto_font_size or min_font_size >= MIN_LOGICAL_FONT_SIZE),
                measurements=vertical_measurements,
                reserved=reserved if overflow_mode else None,
            )
            continue

        omit_outline = (
            blk.custom_color is None and not (allow_overflow and (blk.widen_horizontal or blk.display_bounds is not None))
            and x1 < x2 and y1 < y2
            and can_skip_outline(fg_color, restored=inpainted_bgr[y1:y2, x1:x2])
        )
        options = dict(
            auto=auto_font_size,
            group_start=starts.get(index),
            min_size=scaled_min_font,
            max_size=scaled_max_font,
            min_floor=floor_px if auto_font_size or blk.widen_horizontal else manual_floor,
            source=source,
            widen_horizontal=blk.widen_horizontal,
            horizontal_alignment=blk.horizontal_alignment,
            fallback_start_size=scaled_max_font,
            stroke_for_size=lambda sz: 0 if omit_outline else min(3, sz // 9),
            measure_ink_height=group_ink,
            measure_advance=lambda sz, s: _pillow_line_width(_get_font(sz), s),
            measure_line=measure_line,
            measure_width=measure_width,
            measure_unit_advance=measure_unit_advance,
            display_text=lambda sz, s: _display_text(s, lambda: has_middle_dot(sz)),
        )
        if plan_horizontal:
            hlayout = _cached_horizontal(blk, (x1, y1, x2, y2), options,
                                         (resolved_font, scale, omit_outline), layout_horizontal_text)
        else:
            hlayout = layout_horizontal_text(blk.translated_text, (x1, y1, x2, y2), **options)
        blk.truncated = hlayout.truncated
        if hlayout.truncated and plan_horizontal:
            options.update(min_size=vert_floor, measure_line=expanded_line,
                           stroke_for_size=lambda sz: max(1, min(3, sz // 9)))
            pending[index] = options
            colors[index] = fg_color, stroke_color
            continue
        paint_horizontal(hlayout, (x1, y1, x2, y2), blk, fg_color, stroke_color)

    if pending:
        visible = visible_bounds if visible_bounds is not None else (0, 0, w, h)
        plans = layout_overflow_horizontal(blocks, pending, visible, canvas=(0, 0, w, h),
                                           gap=math.ceil(2 * scale), reserved=reserved)
        for index, (bounds, layout) in plans.items():
            blk = blocks[index]
            blk.truncated = layout.truncated
            if layout.truncated and index in expanded_indices:
                left, top, right, bottom = blk.xyxy
                anchor = max(0, left), max(0, top), min(w, right), min(h, bottom)
                expanded_blocks[index] = blk, anchor, _get_font(layout.font_size), *colors[index]
                continue
            if expanded_indices:
                reserved.append(_ink_bounds(layout, bounds))
            paint_horizontal(layout, bounds, blk, *colors[index], planned=True)

    # Reveal the source beneath failed translations before placing the expanded text.
    for blk in blocks:
        if blk.preserve_source:
            x1, y1, x2, y2 = blk.xyxy
            if max(0, x1) < min(w, x2) and max(0, y1) < min(h, y2):
                pil_rgba.paste((0, 0, 0, 0), (max(0, x1), max(0, y1), min(w, x2), min(h, y2)))

    if expanded_blocks:
        visible = visible_bounds if visible_bounds is not None else (0, 0, w, h)
        occupied = [blk.display_bounds or blk.xyxy for index, blk in enumerate(blocks)
                    if index not in expanded_blocks] + reserved
        if visible[0] < visible[2] and visible[1] < visible[3]:
            for index in sorted(expanded_blocks):
                blk, anchor, font, fg_color, stroke_color = expanded_blocks[index]
                stroke = min(3, font.size // 9)
                bounds, glyphs = layout_expanded_text(
                    blk, anchor, visible, occupied, font.size,
                    lambda s: (vertical_glyph_box(font.size, s, stroke) if blk.vertical
                               else measure_line(font.size, s, stroke)),
                    lambda s: measure_width(font.size, s, 0),
                    unit_advance=lambda s: measure_unit_advance(font.size, s),
                    scale=scale,
                    has_middle_dot=lambda: (vertical_has_middle_dot(font.size) if blk.vertical
                                            else has_middle_dot(font.size)),
                    stroke=stroke,
                )
                x1, y1, x2, y2 = bounds
                layer = Image.new("RGBA", (x2 - x1, y2 - y1))
                expanded_draw = ImageDraw.Draw(layer)
                for x, y, value in glyphs:
                    expanded_draw.text((x, y), value, font=font, fill=(*fg_color, 255),
                                       stroke_width=stroke, stroke_fill=(*stroke_color, 255))
                pil_rgba.alpha_composite(layer, (x1, y1))

    rgba_np = np.array(pil_rgba, dtype=np.uint8)
    rebuild = partial(
        build_overlay_patch, inpainted_bgr, text_mask, blocks, font_path,
        min_font_size, max_font_size, target_language, auto_font_size,
        overlay_font_path, allow_overflow,
    )
    truncated = tuple(index for index, blk in enumerate(blocks) if blk.truncated)
    return OverlayPatch(x=0, y=0, rgba=rgba_np, truncated_indices=truncated, rebuild=rebuild,
                        dpr=dpr, visible_bounds=visible_bounds)
