"""Shared OCR block representation, geometry and text-color helpers."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DetectedBlock:
    """Text region in capture-local pixel coordinates.

    xyxy is (left, top, right, bottom), with exclusive right/bottom edges;
    lines contain text-line polygons, and colors are RGB tuples. Recognition
    adapters attach original text without altering the region's geometry.
    """

    xyxy: tuple[int, int, int, int]
    lines: list[np.ndarray]
    vertical: bool
    fg_rgb: tuple[int, int, int]
    bg_rgb: tuple[int, int, int]
    text: str = ""
    # Shared by split entries for frame-level size estimation only.
    paragraph_lines: list[np.ndarray] | None = None


def _clamp_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(w - 1, int(x1)))
    y1 = max(0, min(h - 1, int(y1)))
    x2 = max(x1 + 1, min(w, int(x2)))
    y2 = max(y1 + 1, min(h, int(y2)))
    return x1, y1, x2, y2


def _has_meaningful_text(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def _has_translatable_screen_text(text: str) -> bool:
    # Leave numeric values, signs, and compact uppercase UI/stat abbreviations in place.
    letters = "".join(char for char in text if char.isalpha())
    if not letters:
        return False
    return not (letters.isascii() and (len(letters) == 1 or (len(letters) == 2 and letters.isupper())))


def _sort_reading_order(
    blocks: list[DetectedBlock], img_h: int, source_language: str
) -> list[DetectedBlock]:
    """Sort blocks in reading order: right-to-left for Japanese manga, left-to-right otherwise."""
    band_h = max(120, img_h // 6)
    rtl = "일본어" in source_language or "아랍어" in source_language
    return sorted(
        blocks,
        key=lambda b: (
            ((b.xyxy[1] + b.xyxy[3]) // 2) // band_h,
            -((b.xyxy[0] + b.xyxy[2]) // 2) if rtl else ((b.xyxy[0] + b.xyxy[2]) // 2),
        ),
    )


def _sample_ink_color(crop: np.ndarray, mask: np.ndarray, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    """Sample solid ink from actual text pixels, preferring colored fill over neutral outlines."""
    if crop.size == 0 or mask.shape != crop.shape[:2]:
        return fallback
    pixels = crop[mask > 0]
    if len(pixels) < 8:
        return fallback
    hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    colored = (hsv[:, 1] >= 65) & (hsv[:, 2] >= 45)
    if np.count_nonzero(colored) >= max(8, len(pixels) * 0.12):
        candidates = pixels[colored]
        hue_bins = hsv[colored, 0].astype(np.int32) // 15
        best = int(np.bincount(hue_bins, minlength=12).argmax())
        candidates = candidates[hue_bins == best]
    else:
        candidates = pixels
    # Quantized mode avoids averaging white borders with dark or colored ink.
    bins = candidates.astype(np.int32) // 24
    codes = bins[:, 0] * 121 + bins[:, 1] * 11 + bins[:, 2]
    selected = candidates[codes == np.bincount(codes).argmax()]
    return tuple(int(value) for value in np.median(selected, axis=0)[::-1])
