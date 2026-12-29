"""Frame-local OCR cleanup, independent of the recognition engine or renderer.

Only compare geometry within one capture. Reject implausibly large source
glyphs and suppress repeated text at substantially overlapping coordinates;
identical text in separate speech bubbles remains independent.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
import re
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
    contained_overlap: float = 0.75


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


_LATIN = r"[a-zà-öø-ÿā-ɏ\u1e00-\u1eff]"
_WORD = rf"{_LATIN}+(?:['-]{_LATIN}+)*"
_KANJI_NUMERALS = "〇零一二三四五六七八九十百千万億兆"
_QUANTITY = rf"(?:\d+(?:,\d{{3}})*(?:\.\d+)?|\.\d+|[{_KANJI_NUMERALS}]+)"
_NUMBER = rf"[+-]?{_QUANTITY}(?:\s*[-~〜～]\s*[+-]?{_QUANTITY})*"
_READING_TOKEN = re.compile(rf"{_NUMBER}|{_WORD}|\S")
_BRACKETS = {"(": ")", "[": "]", "{": "}", "【": "】", "『": "』", "「": "」",
             "〈": "〉", "《": "》", "“": "”", "‘": "’"}
_CLOSING_BRACKETS = frozenset(_BRACKETS.values())
_READING_FORMS = str.maketrans({"‐": "-", "‑": "-", "–": "-", "−": "-"})
_NUMERIC_TOKEN = re.compile(_NUMBER)
_LATIN_TOKEN = re.compile(_WORD)


def _reading_tokens(text: str) -> tuple[str, ...]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    # Normalize curly apostrophes inside words while retaining paired quotes.
    normalized = re.sub(rf"(?<={_LATIN})’(?={_LATIN})", "'", normalized)
    normalized = normalized.translate(_READING_FORMS)
    return tuple("".join(token.split()) for token in _READING_TOKEN.findall(normalized))


def _area(block: DetectedBlock) -> int:
    left, top, right, bottom = block.xyxy
    return max(0, right - left) * max(0, bottom - top)


def _overlap(a: DetectedBlock, b: DetectedBlock) -> int:
    ax1, ay1, ax2, ay2 = a.xyxy
    bx1, by1, bx2, by2 = b.xyxy
    return max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))


def _same_region(a: DetectedBlock, b: DetectedBlock, policy: OCRFilterPolicy) -> bool:
    area_a, area_b = _area(a), _area(b)
    if not area_a or not area_b:
        return False
    overlap = _overlap(a, b)
    # Require substantial coverage of BOTH regions. This avoids dropping a
    # small independent caption merely because it is inside a much larger box.
    return (overlap >= min(area_a, area_b) * policy.smaller_overlap
            and overlap >= max(area_a, area_b) * policy.larger_overlap)


def _nearly_contains(a: DetectedBlock, b: DetectedBlock, smaller: int, policy: OCRFilterPolicy) -> bool:
    return smaller > 0 and _overlap(a, b) >= smaller * policy.contained_overlap


_KANA_CHAR = r"[\u3041-\u3096\u309d-\u309f\u30a1-\u30fa\u30fc-\u30ff]"
_KANA_READING = re.compile(rf"{_KANA_CHAR}+")
_MIXED_READING = re.compile(rf"(?:{_KANA_CHAR}|\d){{2,3}}")
_KANA_OR_HAN = re.compile(r"[\u3041-\u3096\u309d-\u309f\u30a1-\u30fa\u30fc-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_CARD_IDENTIFIER = re.compile(r"[A-Z0-9]+-[A-Z0-9]+")


def _at_body_top(fragment: DetectedBlock, line, line_height: float, *, crosses=False) -> bool:
    left, top, right, bottom = fragment.xyxy
    line_left, line_top, line_right = line
    horizontal_overlap = min(right, line_right) - max(left, line_left)
    return (
        (top < line_top < bottom if crosses
         else top <= line_top and bottom >= line_top - 0.15 * line_height)
        and horizontal_overlap >= 0.85 * (right - left)
    )


def suppress_document_furigana(blocks: list[DetectedBlock]) -> list[DetectedBlock]:
    """Drop tiny readings inside or immediately above horizontal body text."""
    body_blocks = []
    legacy_bodies = []
    japanese_paragraphs = []
    fragments = []
    for index, block in enumerate(blocks):
        if block.vertical:
            continue
        count = _visible_char_count(block.text)
        reading = "".join(unicodedata.normalize("NFKC", block.text).split())
        kana_only = _KANA_READING.fullmatch(reading) is not None
        mixed = (_MIXED_READING.fullmatch(reading) and any(char.isdecimal() for char in reading)
                 and re.search(_KANA_CHAR, reading))
        long_body = count >= 12
        has_kana_or_han = bool(_KANA_OR_HAN.search(reading))
        if long_body and has_kana_or_han:
            dimensions = _line_dimensions(block)
            if dimensions:
                legacy_bodies.append((block, median(short for short, _ in dimensions)))
        has_han = any(unicodedata.name(char, "").startswith(("CJK UNIFIED", "CJK COMPATIBILITY"))
                      for char in reading)
        label = (reading.isdecimal() or (count == 1 and has_han)
                 or "©" in reading or (reading.startswith("【") and reading.endswith("】"))
                 or (_CARD_IDENTIFIER.fullmatch(reading) and any(char.isdecimal() for char in reading)))
        if not label and (kana_only or mixed or 1 <= count <= 5):
            fragments.append((index, block, kana_only, mixed))
        if not (long_body or has_han):
            continue
        body_lines = []
        for line in block.lines:
            points = np.asarray(line, dtype=np.float32).reshape(-1, 2)
            if len(points) < 3 or not np.isfinite(points).all():
                continue
            _, sides, _ = cv2.minAreaRect(points)
            thickness = min(sides)
            if thickness > 0:
                left, top = points.min(axis=0)
                right, bottom = points.max(axis=0)
                body_lines.append(((left, top, right), bottom, thickness))
                body_blocks.append((block, (left, top, right), thickness, long_body,
                                    has_kana_or_han))
        if long_body and has_han and re.search(_KANA_CHAR, reading) and len(body_lines) >= 2:
            japanese_paragraphs.append((block, sorted(body_lines, key=lambda entry: entry[0][1])))

    suppressed = set()
    for index, fragment, kana_only, mixed in fragments:
        height = fragment.xyxy[3] - fragment.xyxy[1]
        area = _area(fragment)
        if area <= 0:
            continue
        if not kana_only and any(
            fragment is not body
            and height < 0.60 * line_height
            and _overlap(fragment, body) >= 0.85 * area
            for body, line_height in legacy_bodies
        ):
            suppressed.add(index)
            continue
        if not (kana_only or mixed):
            continue
        max_height_ratio = 0.80 if kana_only else 0.60
        if any(
            fragment is not body
            and height < max_height_ratio * line_height
            and (
                _at_body_top(fragment, line, line_height)
                if kana_only else
                (long_body and has_kana_or_han
                 and fragment.xyxy[1] < line[1]
                 and _at_body_top(fragment, line, line_height, crosses=True))
            )
            for body, line, line_height, long_body, has_kana_or_han in body_blocks
        ):
            suppressed.add(index)
            continue
        if not kana_only:
            continue
        if any(
            fragment is not body and height < 0.80 * line_height
            and _overlap(fragment, body) >= 0.85 * area
            for body, line_height in legacy_bodies
        ):
            suppressed.add(index)
            continue
        left, top, right, bottom = fragment.xyxy
        average_width = (right - left) / _visible_char_count(fragment.text)
        if any(
            fragment is not body and _overlap(fragment, body) >= 0.85 * area
            and any(
                upper_bottom <= top <= line[1] and bottom <= line[1]
                and height < line_height and average_width < 0.80 * line_height
                and _at_body_top(fragment, line, line_height)
                for (_, upper_bottom, _), (line, _, line_height) in zip(lines, lines[1:])
            )
            for body, lines in japanese_paragraphs
        ):
            suppressed.add(index)
    return [block for index, block in enumerate(blocks) if index not in suppressed]


def _short(tokens: tuple[str, ...]) -> bool:
    words = [token for token in tokens if any(char.isalnum() for char in token)]
    significant = "".join(char for token in words for char in token if char.isalnum())
    # Short Latin words and up to four CJK characters are weak evidence
    # of duplication: they commonly occur as labels or reactions.
    latin_word = len(words) == 1 and _LATIN_TOKEN.fullmatch(words[0])
    return (latin_word and len(significant) <= 12
            or len(significant) <= (5 if significant.isascii() else 4))


def _bracket_errors(tokens: tuple[str, ...]) -> int:
    expected = []
    errors = 0
    for token in tokens:
        if token in _BRACKETS:
            expected.append(_BRACKETS[token])
        elif token in _CLOSING_BRACKETS:
            if not expected or expected.pop() != token:
                errors += 1
    return errors + len(expected)


@lru_cache(maxsize=1024)
def _word_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for index, char in enumerate(a, 1):
        current = [index]
        for column, other in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (char != other)))
        previous = current
    return previous[-1]


def _approximate_substring(needle: tuple[str, ...], haystack: tuple[str, ...]) -> bool:
    """Levenshtein distance to the best substring, allowing free outer text."""
    length = sum(map(len, needle))
    edits = length * 15 // 100
    if length < 8 or length > sum(map(len, haystack)) + edits:
        return False
    missing = Counter(needle) - Counter(haystack)
    if sum(missing.values()) > edits or any(_NUMERIC_TOKEN.fullmatch(token) for token in missing):
        return False
    blocked = edits + 1
    insertion_costs = [blocked if _NUMERIC_TOKEN.fullmatch(token) else len(token) for token in haystack]
    previous = [0] * (len(haystack) + 1)
    for token in needle:
        numeric = bool(_NUMERIC_TOKEN.fullmatch(token))
        deletion = blocked if numeric else len(token)
        latin = bool(_LATIN_TOKEN.fullmatch(token))
        current = [previous[0] + deletion]
        for column, (other, insertion) in enumerate(zip(haystack, insertion_costs), 1):
            if token == other:
                substitution = 0
            elif numeric or _NUMERIC_TOKEN.fullmatch(other):
                substitution = blocked
            elif latin and _LATIN_TOKEN.fullmatch(other) and token not in other and other not in token:
                substitution = _word_distance(token, other)
            elif not latin and not _LATIN_TOKEN.fullmatch(other):
                substitution = 1
            else:
                substitution = blocked
            current.append(min(current[-1] + insertion, previous[column] + deletion,
                               previous[column - 1] + substitution))
        if min(current) > edits:
            return False
        previous = current
    return min(previous) <= edits


def _reading_occurrences(text: tuple[str, ...], fragment: tuple[str, ...]) -> int:
    size = len(fragment)
    return sum(text[start:start + size] == fragment for start in range(len(text) - size + 1))


def _covers_reading(text: tuple[str, ...], fragment: tuple[str, ...]) -> bool:
    if _reading_occurrences(text, fragment):
        return True
    return _approximate_substring(fragment, text)


def _covers_after_damaged_quote(text: tuple[str, ...], fragment: tuple[str, ...]) -> bool:
    # A missing opener can mark a damaged field. Require the same field
    # label and matching context on both sides before discounting its number.
    if _bracket_errors(text) or not _bracket_errors(fragment):
        return False
    for start, (opening, actual) in enumerate(zip(text, fragment)):
        if opening == actual:
            continue
        closing = _BRACKETS.get(opening)
        if not start or closing is None or closing not in fragment[start:] or closing not in text[start:]:
            return False
        end = text.index(closing, start)
        damaged_end = fragment.index(closing, start)
        suffix = fragment[damaged_end + 1:]
        return (end == damaged_end + 1 and end > start + 2
                and _NUMERIC_TOKEN.fullmatch(actual) and _NUMERIC_TOKEN.fullmatch(text[start + 1])
                and fragment[start + 1:damaged_end] == text[start + 2:end]
                and len(suffix) >= max(8, len(fragment) // 2)
                and _covers_reading(text[end + 1:], suffix))
    return False


def _short_tail(text: tuple[str, ...], fragment: tuple[str, ...],
                outer: DetectedBlock, inner: DetectedBlock) -> bool:
    word = "".join(token for token in fragment if token.isalpha())
    if not (2 <= len(word) <= 4
            and any(unicodedata.name(char, "").startswith("CJK UNIFIED") for char in word)
            and len(text) >= len(fragment) * 3 and text[-len(fragment):] == fragment
            and _reading_occurrences(text, fragment) == 1
            and text[-len(fragment) - 1].isalnum()):
        return False
    x1, y1, x2, y2 = outer.xyxy
    left, top, right, bottom = inner.xyxy
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    # A vertical tail belongs in the last (leftmost) column. Pair labels
    # without line metadata can infer vertical orientation from the crop.
    vertical = outer.vertical or inner.vertical or (not outer.lines and bottom - top > right - left)
    if vertical:
        return center_x <= x1 + (x2 - x1) / 3
    return center_x >= x1 + (x2 - x1) * 0.6 and center_y >= y1 + (y2 - y1) * 0.6


class _SpatialTextDeduplicator:
    def __init__(self, policy: OCRFilterPolicy) -> None:
        self._policy = policy
        self._seen: dict[tuple[str, ...], list[DetectedBlock]] = {}

    def accept(self, block: DetectedBlock, key: tuple[str, ...], *, preserve_short: bool = False) -> bool:
        if not key or preserve_short:
            return True
        seen = self._seen.setdefault(key, [])
        if any(_same_region(prior, block, self._policy) for prior in seen):
            return False
        seen.append(block)
        return True


class FrameOCRFilter:
    """Apply one reference size and duplicate detector across OCR batches.

    Derive the size reference from all detected lines before OCR. Comic
    recognition resolves geometry candidates together before submitting them.
    """

    def __init__(self, detected: list[DetectedBlock], policy: OCRFilterPolicy = DEFAULT_POLICY) -> None:
        self.policy = policy
        # Use geometry-only estimates for the reference: OCR misread lengths
        # must not inflate the baseline. Lower median handles a page with only
        # one normal block and one huge outlier without averaging them.
        sizes = []
        seen_paragraphs = set()
        for block in detected:
            if block.paragraph_lines is not None:
                key = id(block.paragraph_lines)
                if key in seen_paragraphs:
                    continue
                seen_paragraphs.add(key)
                block = replace(block, lines=block.paragraph_lines)
            size = estimate_glyph_size(block)
            if size is not None:
                sizes.append(size)
        self.reference_size = float(median_low(sizes)) if len(sizes) >= 2 else None
        self._source_duplicates = _SpatialTextDeduplicator(policy)

    def recognition_group_ends(self, detected: list[DetectedBlock], batch_size: int) -> list[int]:
        """Return batch ends where no containment candidate crosses the boundary."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        areas = [_area(block) for block in detected]
        last_candidate = list(range(len(detected)))
        for index, block in enumerate(detected):
            # Pairs in one OCR batch already arrive together.
            next_batch = (index // batch_size + 1) * batch_size
            for other in range(len(detected) - 1, next_batch - 1, -1):
                if _nearly_contains(block, detected[other], min(areas[index], areas[other]), self.policy):
                    last_candidate[index] = other
                    break

        ends = []
        furthest = -1
        for index, other in enumerate(last_candidate):
            furthest = max(furthest, other)
            end = index + 1
            if furthest < end and (end % batch_size == 0 or end == len(detected)):
                ends.append(end)
        return ends

    def filter_recognized(self, blocks: list[DetectedBlock]) -> list[DetectedBlock]:
        accepted = []
        for block in blocks:
            if self.reference_size is not None:
                size = estimate_glyph_size(block, recognized=True)
                if size is not None and size >= self.reference_size * self.policy.oversize_ratio:
                    continue
            accepted.append(block)

        readings = [_reading_tokens(block.text) for block in accepted]
        short = [_short(reading) for reading in readings]
        areas = [_area(block) for block in accepted]
        lengths = [sum(map(len, reading)) for reading in readings]
        bracket_errors = [_bracket_errors(reading) for reading in readings]
        # A damaged bracket weakens a comparable reading. Keep comparing
        # only against retained readings so fragments cannot suppress others.
        retained = set()
        priority = sorted(
            range(len(accepted)),
            key=lambda i: (lengths[i] - 2 * bracket_errors[i], -bracket_errors[i], areas[i]),
            reverse=True,
        )
        for index in priority:
            block, fragment = accepted[index], readings[index]
            if any(self._covered_by(block, fragment, short[index], areas[index],
                                    accepted[other], readings[other], areas[other])
                   for other in retained):
                continue
            retained.add(index)

        return [block for index, block in enumerate(accepted)
                if index in retained and self._source_duplicates.accept(
                    block, readings[index], preserve_short=short[index])]

    def _covered_by(self, block: DetectedBlock, fragment: tuple[str, ...], short: bool, area: int,
                    other: DetectedBlock, text: tuple[str, ...], other_area: int) -> bool:
        if not text or not _nearly_contains(block, other, min(area, other_area), self.policy):
            return False
        if not fragment:
            return other_area > area and _overlap(block, other) == area
        if short:
            compact = area <= other_area * self.policy.larger_overlap
            return compact and (_short_tail(text, fragment, other, block)
                                or (text == fragment and _overlap(block, other) == area))
        return (_covers_reading(text, fragment)
                or (area > other_area and _covers_after_damaged_quote(text, fragment)))

    def filter_translated(self, blocks: list[DetectedBlock], translations: list[str]) -> list[tuple[DetectedBlock, str]]:
        """Also catch different OCR readings that yield the same translation."""
        duplicates = _SpatialTextDeduplicator(self.policy)
        return [(block, text) for block, text in zip(blocks, translations)
                if duplicates.accept(block, _reading_tokens(text),
                                     preserve_short=_short(_reading_tokens(block.text)))]
