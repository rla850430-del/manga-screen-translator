from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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


def _measure_source_rows(
    lines: list[np.ndarray], mask: np.ndarray | None,
) -> tuple[SourceRow, ...]:
    fragments = []
    for line in lines or ():
        if line.size < 4 or line.size % 2 or not np.isfinite(line).all():
            continue
        points = line.reshape(-1, 2)
        x0, y0 = map(int, points.min(axis=0))
        x1, y1 = map(int, points.max(axis=0))
        if x1 <= x0 or y1 <= y0:
            continue
        if mask is not None:
            h, w = mask.shape[:2]
            x0, x1 = np.clip((x0, x1 + 1), 0, w)
            y0, y1 = np.clip((y0, y1 + 1), 0, h)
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

    # Coalesce equal centers before taking consecutive row differences.
    groups_by_center: dict[int, list[tuple[int, int, int, int]]] = {}
    for group, (top, bottom) in zip(groups, ranges):
        groups_by_center.setdefault(top + bottom, []).extend(group)

    rows = []
    for group in groups_by_center.values():
        left, top, right, bottom = np.asarray(group).T
        bounds = (int(left.min()), int(top.min()), int(right.max()), int(bottom.max()))
        heights = []
        for x0, y0, x1, y1 in group:
            height = y1 - y0
            if mask is not None:
                roi = mask[y0:y1, x0:x1]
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
) -> SourceLayout:
    rows = () if vertical else _measure_source_rows(lines, mask)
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
        if mask is not None:
            h, w = mask.shape[:2]
            x1, x2 = np.clip((x1, x2 + 1), 0, w)
            y1, y2 = np.clip((y1, y2 + 1), 0, h)
        if x2 <= x1 or y2 <= y1:
            continue

        line_thickness = x2 - x1 if vertical else y2 - y1
        if mask is not None:
            ink_x, ink_y, ink_w, ink_h = cv2.boundingRect(mask[y1:y2, x1:x2])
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


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[str]:
    """Wrap text by word first, then character-level for CJK or long tokens."""
    lines: list[str] = []
    for paragraph in text.splitlines() or [text]:
        words = paragraph.split(" ")
        current = ""
        for word in words:
            candidate = word if not current else f"{current} {word}"
            bbox = draw.textbbox((0, 0), candidate, font=font)
            if (bbox[2] - bbox[0]) <= max_width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                    current = ""
                # Check if single word itself is wider than max_width
                w_bbox = draw.textbbox((0, 0), word, font=font)
                if (w_bbox[2] - w_bbox[0]) <= max_width:
                    current = word
                else:
                    buf = ""
                    for ch in word:
                        test = buf + ch
                        c_bbox = draw.textbbox((0, 0), test, font=font)
                        if (c_bbox[2] - c_bbox[0]) <= max_width or not buf:
                            buf = test
                        else:
                            lines.append(buf)
                            buf = ch
                    current = buf
        if current:
            lines.append(current)
    return [ln for ln in lines if ln.strip()] or [text]


def _ink_box(
    font: ImageFont.FreeTypeFont, text: str, stroke: int,
) -> tuple[int, int, int, int]:
    glyphs, (offset_x, offset_y) = font.getmask2(text, stroke_width=stroke)
    left, top, right, bottom = glyphs.getbbox() or (0, 0, 0, 0)
    return left + offset_x, top + offset_y, right + offset_x, bottom + offset_y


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
) -> None:
    x1, y1, x2, y2 = bounds
    glyphs = "".join(text.split())
    if not glyphs:
        return
    characters = set(glyphs)
    best = None
    lo, hi = min_size, max_size
    while lo <= hi:
        size = (lo + hi) // 2
        font = ImageFont.truetype(font_path, size)
        stroke = min(3, size // 9)
        boxes = {char: _ink_box(font, char, stroke) for char in characters}
        glyph_w = max(right - left for left, _, right, _ in boxes.values())
        glyph_h = max(bottom - top for _, top, _, bottom in boxes.values())
        row_pitch = max(size, glyph_h) + max(1, round(size * 0.10))
        col_pitch = max(size, glyph_w) + max(1, round(size * 0.15))
        capacity = 1 + (y2 - y1 - glyph_h) // row_pitch
        if capacity < 1:
            hi = size - 1
            continue

        columns = [glyphs[start:start + capacity] for start in range(0, len(glyphs), capacity)]
        width = glyph_w + (len(columns) - 1) * col_pitch
        height = glyph_h + (max(map(len, columns)) - 1) * row_pitch
        ink_size = max(glyph_w, glyph_h) - 2 * stroke
        matches_source = source_glyph_size is None or ink_size <= source_glyph_size
        if width <= x2 - x1 and matches_source:
            best = font, stroke, boxes, columns, row_pitch, col_pitch, glyph_w, glyph_h, width, height
            lo = size + 1
        else:
            hi = size - 1

    if best is None:
        if min_size > 1:
            _draw_vertical_text(
                draw, text, font_path, bounds, center, 1, min_size - 1,
                source_glyph_size, fg_color, stroke_color, rtl,
            )
        return

    column_count = len(best[3])
    if column_count > 1:
        desired_rows = (len(glyphs) + column_count - 2) // (column_count - 1)
        compact_size = min(best[0].size - 1, int((y2 - y1) / (desired_rows * 1.10)))
        if compact_size >= max(min_size, round(best[0].size * 0.85)):
            return _draw_vertical_text(
                draw, text, font_path, bounds, center, compact_size, compact_size,
                source_glyph_size, fg_color, stroke_color, rtl,
            )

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
    min_font_size: int = 11,
    max_font_size: int = 28,
    target_language: str = "한국어",
    auto_font_size: bool = True,
    overlay_font_path: str = "",
    allow_overflow: bool = False,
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

    for blk in blocks:
        if blk.preserve_source or not blk.translated_text.strip():
            continue
        x1, y1, x2, y2 = blk.xyxy
        source = blk.source_layout
        left, top, right, bottom = source.bounds if source else blk.xyxy
        cx, cy = (left + right) / 2, (top + bottom) / 2

        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)

        glyph_size = source.glyph_size if auto_font_size and source else None
        if glyph_size is None:
            min_size, max_size = min_font_size, max_font_size
        else:
            min_size, max_size = 1, max(1, round(glyph_size * 2))

        fg_color, stroke_color = _choose_text_colors(
            blk.fg_rgb, blk.bg_rgb, rgb, (x1, y1, x2, y2)
        )
        if blk.custom_color is not None or blk.preserve_color:
            fg_color = blk.custom_color if blk.custom_color is not None else blk.fg_rgb
            stroke_color = contrast_outline(fg_color)
        if blk.display_bounds is not None:
            x1, y1, x2, y2 = blk.display_bounds
        if allow_overflow and not blk.widen_horizontal:
            # Keep the preferred size and give the text room along its writing direction.
            min_size = max_size = max(1, round(glyph_size)) if glyph_size is not None else max_font_size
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
            _draw_vertical_text(
                draw, blk.translated_text, resolved_font, (x1, y1, x2, y2),
                (cx, cy), min_size, max_size, glyph_size, fg_color, stroke_color, blk.vertical_rtl,
            )
            continue

        layout = _fit_text_layout(
            draw, blk.translated_text, resolved_font, x2 - x1, y2 - y1,
            min_size, max_size, glyph_size,
        )
        if layout is None:
            # The manual minimum may be too large for a clipped capture region.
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
        left_aligned = not blk.widen_horizontal and source is not None and source.left_aligned
        text_width = max(bb[2] - bb[0] for bb in boxes)
        left_anchor = max(x1, min(left - stroke, x2 - text_width))

        for line, (bx1, by1, bx2, by2) in zip(lines, boxes):
            width = bx2 - bx1
            if blk.widen_horizontal:
                if blk.horizontal_alignment == "left":
                    tx = x1
                elif blk.horizontal_alignment == "right":
                    tx = x2 - width
                else:
                    tx = x1 + (x2 - x1 - width) // 2
            elif left_aligned:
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

    rgba_np = np.array(pil_rgba, dtype=np.uint8)
    # Leave failed translations transparent, including when LaMa ran concurrently.
    for blk in blocks:
        if blk.preserve_source:
            x1, y1, x2, y2 = blk.xyxy
            rgba_np[max(0, y1):min(h, y2), max(0, x1):min(w, x2), 3] = 0
    return OverlayPatch(x=0, y=0, rgba=rgba_np)
