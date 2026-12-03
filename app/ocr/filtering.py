"""Frame-local OCR cleanup, independent of the recognition engine or renderer.

Only compare geometry within one capture. Reject implausibly large source
glyphs and suppress repeated text at substantially overlapping coordinates;
identical text in separate speech bubbles remains independent.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import median, median_low
import unicodedata

import cv2
import numpy as np

from .common import DetectedBlock


@dataclass(frozen=True)
class OCRFilterPolicy:
    """Thresholds in one place so future OCR adapters can tune them."""

    oversize_ratio: float = 5.0
    smaller_overlap: float = 0.65
    larger_overlap: float = 0.40


DEFAULT_POLICY = OCRFilterPolicy()


def _line_dimensions(block: DetectedBlock) -> list[tuple[float, float]]:
    dimensions = []
    for line in block.lines:
        points = np.asarray(line, dtype=np.float32).reshape(-1, 2)
        if len(points) < 2 or not np.isfinite(points).all():
            continue
        # The short side of the oriented rectangle is the glyph/line
        # thickness, not the whole paragraph height or rotated AABB.
        _, sides, _ = cv2.minAreaRect(points)
        short, long = sorted(sides)
        if short > 0 and long > 0:
            dimensions.append((short, long))
    return dimensions


def _visible_char_count(text: str) -> int:
    return sum(not char.isspace() and not unicodedata.combining(char) for char in text)


def estimate_glyph_size(block: DetectedBlock, *, recognized: bool = False) -> float | None:
    """Estimate source glyph size in capture pixels, not destination font size.

    Without line geometry, a whole paragraph box is not a reliable measure.
    Short recognized fragments are the exception: a long single-character
    bar often has a narrow bounding box but an implausible character advance.
    """
    dimensions = _line_dimensions(block)
    count = _visible_char_count(block.text) if recognized else 0
    if dimensions:
        thickness = float(median(short for short, _ in dimensions))
        if len(dimensions) == 1 and 0 < count <= 3:
            return max(thickness, dimensions[0][1] / count)
        return thickness
    if 0 < count <= 3:
        left, top, right, bottom = block.xyxy
        short, long = sorted((right - left, bottom - top))
        if short > 0:
            return max(float(short), long / count)
    return None


def _normalized_text(text: str) -> str:
    # OCR engines disagree on whitespace/full-width forms; don't conflate
    # punctuation or genuinely different text in the same region.
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def _same_region(a: DetectedBlock, b: DetectedBlock, policy: OCRFilterPolicy) -> bool:
    ax1, ay1, ax2, ay2 = a.xyxy
    bx1, by1, bx2, by2 = b.xyxy
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    if not area_a or not area_b:
        return False
    overlap = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    # Require substantial coverage of BOTH regions. This avoids dropping a
    # small independent caption merely because it is inside a much larger box.
    return (overlap >= min(area_a, area_b) * policy.smaller_overlap
            and overlap >= max(area_a, area_b) * policy.larger_overlap)


class _SpatialTextDeduplicator:
    def __init__(self, policy: OCRFilterPolicy) -> None:
        self._policy = policy
        self._seen: dict[str, list[DetectedBlock]] = {}

    def accept(self, block: DetectedBlock, text: str) -> bool:
        key = _normalized_text(text)
        if not key:
            return True
        seen = self._seen.setdefault(key, [])
        if any(_same_region(prior, block, self._policy) for prior in seen):
            return False
        seen.append(block)
        return True


class FrameOCRFilter:
    """Apply one reference size and duplicate detector across OCR batches.

    Comic recognition is streamed in batches, so derive the reference from
    all detected lines before OCR and retain duplicate state until frame end.
    Whole-screen recognizers may supply already recognized blocks instead.
    """

    def __init__(self, detected: list[DetectedBlock], policy: OCRFilterPolicy = DEFAULT_POLICY) -> None:
        self.policy = policy
        # Use geometry-only estimates for the reference: OCR misread lengths
        # must not inflate the baseline. Lower median handles a page with only
        # one normal block and one huge outlier without averaging them.
        sizes = [size for block in detected if (size := estimate_glyph_size(block)) is not None]
        self.reference_size = float(median_low(sizes)) if len(sizes) >= 2 else None
        self._source_duplicates = _SpatialTextDeduplicator(policy)

    def filter_recognized(self, blocks: list[DetectedBlock]) -> list[DetectedBlock]:
        accepted = []
        for block in blocks:
            if self.reference_size is not None:
                size = estimate_glyph_size(block, recognized=True)
                if size is not None and size >= self.reference_size * self.policy.oversize_ratio:
                    continue
            if self._source_duplicates.accept(block, block.text):
                accepted.append(block)
        return accepted

    def filter_translated(self, blocks: list[DetectedBlock], translations: list[str]) -> list[tuple[DetectedBlock, str]]:
        """Also catch different OCR readings that yield the same translation."""
        duplicates = _SpatialTextDeduplicator(self.policy)
        return [(block, text) for block, text in zip(blocks, translations) if duplicates.accept(block, text)]
