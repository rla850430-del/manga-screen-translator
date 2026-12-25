"""Fast image-statistics selector for automatic comic vs. document OCR mode.

Decides whether a captured frame resembles a dense horizontal-text layout
(e.g., game card description boxes, web/news articles, documents) or should
stay in comic (vertical speech-bubble) mode. Uses only NumPy and OpenCV with
no OCR models or learned weights.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Tunable thresholds (kept together at top of file for sample calibration)
# ---------------------------------------------------------------------------

# Working resolution limits (preserves small card/article text >= 10px while keeping p95 <= 20ms)
WORK_MAX_HEIGHT = 900
WORK_MAX_WIDTH = 1440
MIN_IMAGE_DIM = 64

# Polarity-invariant local contrast foreground extraction
LOCAL_BG_HEIGHT_RATIO = 0.035      # local mean window size as fraction of work height
LOCAL_BG_MIN_KERNEL = 11
CONTRAST_THRESHOLD = 20            # pixel contrast against local mean (0..255)
MIN_FOREGROUND_RATIO = 0.0015      # skip a polarity mask if almost empty
MAX_FOREGROUND_RATIO = 0.38        # skip pure pixel-noise masks (>38% contrast pixels)

# Candidate small-glyph connected component bounds (relative to work size)
MIN_CHAR_HEIGHT_RATIO = 0.005      # keeps small kana/lowercase so lines do not break
MAX_CHAR_HEIGHT_RATIO = 0.044
MIN_CHAR_HEIGHT_PX = 3
MAX_CHAR_WIDTH_RATIO = 0.35        # allows touching words, rejects wide bars/frames
MIN_CHAR_FILL_RATIO = 0.08
MAX_CHAR_FILL_RATIO = 0.94         # tolerates dense low-res kanji; solid bars rejected below
SOLID_BAR_ASPECT = 2.8
SOLID_BAR_FILL_RATIO = 0.78

# Horizontal line formation & verification
HORIZ_DILATE_HEIGHT_RATIO = 0.016  # bridges intra-line character/word gaps
HORIZ_DILATE_MIN_PX = 5
LINE_MERGE_MAX_GAP_MULT = 2.6      # merges co-linear segments up to 2.6x line height
LINE_MERGE_Y_TOL_RATIO = 0.45
LINE_MERGE_HEIGHT_RATIO = 1.85
LINE_MERGE_BASELINE_TOL_RATIO = 0.35
LINE_MERGE_BASELINE_VOVERLAP = 0.60
LINE_MERGE_BASELINE_HEIGHT_RATIO = 2.05

MIN_LINE_HEIGHT_RATIO = 0.0075
MAX_LINE_HEIGHT_RATIO = 0.046
MIN_LINE_ASPECT = 3.0              # pre-stack fragment width / height
MIN_LINE_WIDTH_RATIO = 0.08        # pre-stack fragment fraction of work width
MIN_LINE_INK_FILL = 0.08
MAX_LINE_INK_FILL = 0.82
MIN_LINE_TRANSITIONS_PER_CELL = 0.50  # rejects plain horizontal dividers/borders

# Grouping horizontal lines into aligned vertical stacks (columns/boxes)
STACK_MIN_X_OVERLAP = 0.30         # overlap relative to narrower of line/stack
STACK_HEIGHT_RATIO_MAX = 2.0       # accommodates furigana-bearing vs plain lines
STACK_MIN_PITCH_MULT = 0.85        # allows tight English lines with ascenders/descenders
STACK_MAX_GAP_MULT = 4.8           # allows paragraph/section breaks or missing lines
SAME_ROW_Y_TOL_RATIO = 0.50        # unites split fragments on the same logical row
SAME_ROW_MAX_GAP_MULT = 5.0        # max gap outside stack bounds for same-row union
DUP_ROW_MAX_MERGED_HEIGHT_MULT = 1.35  # merge vertically-split same-row duplicates only if height stays ~1 line
SUBSTACK_SPLIT_GAP_MULT = 3.0      # split stacks at large breaks for sub-stack check

# Stack qualification & regularity thresholds
MIN_STACK_LINES = 5
MIN_LONG_LINES = 4
LONG_LINE_ASPECT = 5.5
MIN_STACK_WIDTH_RATIO = 0.20
MIN_MEDIAN_LINE_ASPECT = 6.0
MIN_STACK_WIDTH_FILL = 0.42        # median(fragment_union_w / stack_w)
MAX_HEIGHT_DISPERSION = 0.35       # robust height dispersion (MAD / median)

# Pitch regularity: base pitch p1 + integer multiples k in {1, 2, 3} + optional repeated paragraph gap p2
MIN_REGULAR_PAIRS = 3
MIN_REGULAR_PAIR_RATIO = 0.55
PITCH_TOLERANCE = 0.18             # relative tolerance around base pitch p1 (and p2)
MIN_PITCH_MULT = STACK_MIN_PITCH_MULT
MAX_BASE_PITCH_MULT = 3.00
MAX_PITCH_HARMONIC = 3             # allow 1-2 missing lines (2*p1, 3*p1)
HARMONIC_TOLERANCE = 0.18          # absolute multiple error |d/p1 - k| for k in {2, 3}
HARMONIC_MIN_PAIR_RATIO = 0.72     # stricter grid ratio when relying on missing-line multiples
SECONDARY_MIN_PAIRS = 2
SECONDARY_MIN_TOTAL_PAIRS = 5
SECONDARY_MIN_TOTAL_RATIO = 0.65
SECONDARY_MIN_SEP_RATIO = 1.32
SECONDARY_MAX_MULT = 3.60

# Directional anisotropy guards (rejects dense vertical comic columns)
MIN_PROJ_ANISOTROPY = 1.25         # row projection modulation / col projection modulation
MIN_ROW_MODULATION = 0.25          # requires genuine inter-line whitespace gutters
VALLEY_THRESHOLD_RATIO = 0.12      # projection below this fraction of mean counts as gutter
MIN_VALLEY_ADVANTAGE = 0.05        # row gutter fraction must exceed col gutter fraction

# Page-level vertical-column dominance penalty (dense vertical manga pages)
VERT_DILATE_HEIGHT_RATIO = 0.016
MIN_VERT_COL_ASPECT = 4.0          # col height / width
MIN_VERT_COL_HEIGHT_RATIO = 0.10   # fraction of work height
MAX_VERT_COL_WIDTH_RATIO = 0.045
VERT_DOMINANCE_RATIO = 2.2         # penalize if vertical text area >> horizontal stack area

# Final document decision threshold (score in [0.0, 1.0])
DOCUMENT_SCORE_THRESHOLD = 0.55


@dataclass(frozen=True)
class ModeChoice:
    """Result of automatic comic vs. document mode selection for one frame."""

    document: bool
    score: float
    reason: str


@dataclass
class _LineCandidate:
    x1: int
    y1: int
    x2: int
    y2: int
    ink: int
    x_spans: tuple[tuple[int, int], ...] = ()

    @property
    def w(self) -> int:
        return self.x2 - self.x1

    @property
    def active_w(self) -> int:
        return sum(b - a for a, b in self.x_spans) if self.x_spans else self.w

    @property
    def h(self) -> int:
        return self.y2 - self.y1

    @property
    def yc(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def aspect(self) -> float:
        return self.active_w / max(1, self.h)


def _clamp01(value: float) -> float:
    return 0.0 if value <= 0.0 else (1.0 if value >= 1.0 else float(value))


def _median_small(values: list[float] | list[int]) -> float:
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return float(s[mid]) if (n & 1) else 0.5 * (s[mid - 1] + s[mid])


def _merge_x_spans(
    spans_a: tuple[tuple[int, int], ...],
    spans_b: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    raw = sorted(spans_a + spans_b)
    if not raw:
        return ()
    out: list[list[int]] = [[raw[0][0], raw[0][1]]]
    for a, b in raw[1:]:
        if a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1][1] = b
        else:
            out.append([a, b])
    return tuple((a, b) for a, b in out)


def _merge_row_candidate(row: _LineCandidate, ln: _LineCandidate) -> _LineCandidate:
    spans_a = row.x_spans or ((row.x1, row.x2),)
    spans_b = ln.x_spans or ((ln.x1, ln.x2),)
    merged_spans = _merge_x_spans(spans_a, spans_b)
    new_active = sum(b - a for a, b in merged_spans)
    added_frac = _clamp01((new_active - row.active_w) / float(max(1, ln.active_w)))
    return _LineCandidate(
        x1=min(row.x1, ln.x1),
        y1=min(row.y1, ln.y1),
        x2=max(row.x2, ln.x2),
        y2=max(row.y2, ln.y2),
        ink=row.ink + int(round(ln.ink * added_frac)),
        x_spans=merged_spans,
    )


def _to_working_gray(bgr_img: np.ndarray) -> np.ndarray | None:
    if bgr_img is None or not isinstance(bgr_img, np.ndarray) or bgr_img.ndim < 2:
        return None
    h, w = bgr_img.shape[:2]
    if h < MIN_IMAGE_DIM or w < MIN_IMAGE_DIM:
        return None
    if bgr_img.ndim == 2:
        gray = bgr_img
    elif bgr_img.shape[2] == 3:
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    elif bgr_img.shape[2] == 4:
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGRA2GRAY)
    else:
        gray = bgr_img[:, :, 0]
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    scale = min(1.0, WORK_MAX_HEIGHT / float(h), WORK_MAX_WIDTH / float(w))
    if scale < 1.0:
        new_w = max(MIN_IMAGE_DIM, int(round(w * scale)))
        new_h = max(MIN_IMAGE_DIM, int(round(h * scale)))
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return gray


def _extract_glyph_mask(fg: np.ndarray, work_h: int, work_w: int) -> np.ndarray | None:
    min_h = max(MIN_CHAR_HEIGHT_PX, int(round(work_h * MIN_CHAR_HEIGHT_RATIO)))
    max_h = max(min_h + 2, int(round(work_h * MAX_CHAR_HEIGHT_RATIO)))
    max_w = max(max_h * 2, int(round(work_w * MAX_CHAR_WIDTH_RATIO)))
    min_area = max(4, int(round(min_h * 1.2)))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=4)
    if num_labels <= 1:
        return None

    ws = stats[1:, cv2.CC_STAT_WIDTH]
    hs = stats[1:, cv2.CC_STAT_HEIGHT]
    areas = stats[1:, cv2.CC_STAT_AREA]
    fills = areas / np.maximum(1, ws * hs)

    valid = (
        (hs >= min_h)
        & (hs <= max_h)
        & (ws >= 2)
        & (ws <= max_w)
        & (areas >= min_area)
        & (fills >= MIN_CHAR_FILL_RATIO)
        & (fills <= MAX_CHAR_FILL_RATIO)
        & ~((ws > hs * SOLID_BAR_ASPECT) & (fills > SOLID_BAR_FILL_RATIO))
    )
    if int(np.count_nonzero(valid)) < MIN_STACK_LINES * 3:
        return None

    keep = np.zeros(num_labels, dtype=np.uint8)
    keep[1:] = valid.astype(np.uint8) * 255
    return keep[labels]


def _segments_colinear_gap(a: list[int], b: list[int], max_line_h: int) -> int | None:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    if max(ay2, by2) - min(ay1, by1) > max_line_h:
        return None
    ah, bh = ay2 - ay1, by2 - by1
    min_h, max_h = (ah, bh) if ah <= bh else (bh, ah)
    if min_h <= 0:
        return None
    h_ratio = max_h / float(min_h)
    v_overlap = min(ay2, by2) - max(ay1, by1)
    same_center = (
        abs(0.5 * (ay1 + ay2 - by1 - by2)) <= LINE_MERGE_Y_TOL_RATIO * min_h
        and h_ratio <= LINE_MERGE_HEIGHT_RATIO
    )
    same_baseline = (
        v_overlap >= LINE_MERGE_BASELINE_VOVERLAP * min_h
        and abs(ay2 - by2) <= LINE_MERGE_BASELINE_TOL_RATIO * max_h
        and h_ratio <= LINE_MERGE_BASELINE_HEIGHT_RATIO
    )
    if not (same_center or same_baseline):
        return None
    gap = ax1 - bx2 if ax1 >= bx2 else (bx1 - ax2 if bx1 >= ax2 else 0)
    return gap if 0 <= gap <= LINE_MERGE_MAX_GAP_MULT * max_h else None


def _merge_colinear_segments(segments: list[list[int]], max_line_h: int) -> list[list[int]]:
    if len(segments) <= 1:
        return segments
    bucket_h = max(4, max_line_h)
    current = sorted(segments, key=lambda s: (s[0], s[1]))
    for _ in range(3):
        merged: list[list[int]] = []
        buckets: dict[int, list[int]] = {}
        changed = False
        for seg in current:
            best_idx = -1
            best_gap = 1e9
            best_dy = 1e9
            syc = 0.5 * (seg[1] + seg[3])
            b = int(syc // bucket_h)
            for nb in (b - 1, b, b + 1):
                for i in buckets.get(nb, ()):
                    m = merged[i]
                    gap = _segments_colinear_gap(seg, m, max_line_h)
                    if gap is None:
                        continue
                    dy = abs(syc - 0.5 * (m[1] + m[3]))
                    if gap < best_gap or (gap == best_gap and dy < best_dy):
                        best_gap, best_dy, best_idx = gap, dy, i
            if best_idx >= 0:
                m = merged[best_idx]
                old_b = int((0.5 * (m[1] + m[3])) // bucket_h)
                m[0], m[1] = min(m[0], seg[0]), min(m[1], seg[1])
                m[2], m[3] = max(m[2], seg[2]), max(m[3], seg[3])
                new_b = int((0.5 * (m[1] + m[3])) // bucket_h)
                if new_b != old_b:
                    buckets[old_b].remove(best_idx)
                    buckets.setdefault(new_b, []).append(best_idx)
                changed = True
            else:
                buckets.setdefault(b, []).append(len(merged))
                merged.append(seg[:])
        current = sorted(merged, key=lambda s: (s[0], s[1]))
        if not changed:
            break
    return current


def _extract_horizontal_lines(
    glyph_mask: np.ndarray, work_h: int, work_w: int,
) -> list[_LineCandidate]:
    kx = max(HORIZ_DILATE_MIN_PX, int(round(work_h * HORIZ_DILATE_HEIGHT_RATIO)))
    dilated = cv2.dilate(glyph_mask, np.ones((1, kx), dtype=np.uint8))
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dilated, connectivity=4)
    if num_labels <= 1:
        return []

    min_h = max(MIN_CHAR_HEIGHT_PX, int(round(work_h * MIN_LINE_HEIGHT_RATIO)))
    max_h = max(min_h + 2, int(round(work_h * MAX_LINE_HEIGHT_RATIO)))
    xs = stats[1:, cv2.CC_STAT_LEFT]
    ys = stats[1:, cv2.CC_STAT_TOP]
    ws = stats[1:, cv2.CC_STAT_WIDTH]
    hs = stats[1:, cv2.CC_STAT_HEIGHT]

    seg_valid = (hs >= min_h) & (hs <= max_h) & (ws >= np.maximum(3, (hs * 0.6).astype(np.int32)))
    indices = np.flatnonzero(seg_valid)
    if indices.size == 0:
        return []

    segments = [
        [int(x), int(y), int(x + w), int(y + h)]
        for x, y, w, h in zip(xs[indices].tolist(), ys[indices].tolist(), ws[indices].tolist(), hs[indices].tolist())
    ]
    merged = _merge_colinear_segments(segments, max_h)

    min_w = max(min_h * MIN_LINE_ASPECT, work_w * MIN_LINE_WIDTH_RATIO)
    lines: list[_LineCandidate] = []
    for x1, y1, x2, y2 in merged:
        w, h = x2 - x1, y2 - y1
        if h < min_h or h > max_h or w < min_w or (w / max(1, h)) < MIN_LINE_ASPECT:
            continue
        roi = glyph_mask[y1:y2, x1:x2]
        ink = int(np.count_nonzero(roi))
        fill = ink / float(max(1, w * h))
        if fill < MIN_LINE_INK_FILL or fill > MAX_LINE_INK_FILL:
            continue
        transitions = int(np.count_nonzero(roi[:, 1:] != roi[:, :-1]))
        cells = max(1.0, w / float(max(1, h)))
        if (transitions / float(max(1, h))) / cells < MIN_LINE_TRANSITIONS_PER_CELL:
            continue
        lines.append(_LineCandidate(x1=x1, y1=y1, x2=x2, y2=y2, ink=ink, x_spans=((x1, x2),)))
    return lines


def _group_line_stacks(lines: list[_LineCandidate]) -> list[list[_LineCandidate]]:
    ordered = sorted(lines, key=lambda ln: (ln.y1, ln.x1))
    stacks: list[list[_LineCandidate]] = []
    stack_meta: list[list[float]] = []  # [sx1_all, sx2_all, h_med, last_y2]

    for ln in ordered:
        # 1) Merge fragments on the same logical row (or vertically-split duplicates of the same line)
        same_stack_i = -1
        same_row_idx = -1
        best_row_gap = 1e9
        for i, (sx1, sx2, h_ref, _) in enumerate(stack_meta):
            if max(ln.h, h_ref) / max(1.0, min(ln.h, h_ref)) > STACK_HEIGHT_RATIO_MAX:
                continue
            st = stacks[i]
            for r_idx in range(len(st) - 1, max(0, len(st) - 2) - 1, -1):
                row = st[r_idx]
                min_h = max(1, min(ln.h, row.h))
                max_h_pair = max(ln.h, row.h)
                v_overlap = min(ln.y2, row.y2) - max(ln.y1, row.y1)
                merged_h = max(ln.y2, row.y2) - min(ln.y1, row.y1)
                row_gap = ln.x1 - row.x2 if ln.x1 >= row.x2 else (row.x1 - ln.x2 if row.x1 >= ln.x2 else 0)
                same_row = (
                    abs(ln.yc - row.yc) <= SAME_ROW_Y_TOL_RATIO * min_h
                    or (v_overlap >= 0.55 * min_h and abs(ln.y2 - row.y2) <= 0.40 * max_h_pair)
                    or (
                        row_gap == 0
                        and merged_h <= DUP_ROW_MAX_MERGED_HEIGHT_MULT * max(h_ref, float(max_h_pair))
                        and (abs(ln.y2 - row.y2) < STACK_MIN_PITCH_MULT * h_ref or v_overlap >= 0.40 * min_h)
                    )
                )
                if not same_row:
                    continue
                in_stack_x = ln.x1 <= sx2 + 2.0 * h_ref and ln.x2 >= sx1 - 2.0 * h_ref
                max_gap = (
                    max(SAME_ROW_MAX_GAP_MULT * h_ref, 0.55 * max(1.0, sx2 - sx1))
                    if in_stack_x
                    else SAME_ROW_MAX_GAP_MULT * max(h_ref, float(max_h_pair))
                )
                if 0 <= row_gap <= max_gap and row_gap < best_row_gap:
                    best_row_gap, same_stack_i, same_row_idx = row_gap, i, r_idx

        if same_stack_i >= 0:
            st = stacks[same_stack_i]
            st[same_row_idx] = _merge_row_candidate(st[same_row_idx], ln)
            if len(st) >= 2 and st[-2].y2 > st[-1].y2:
                st[-2], st[-1] = st[-1], st[-2]
            stack_meta[same_stack_i] = [
                float(min(item.x1 for item in st)),
                float(max(item.x2 for item in st)),
                _median_small([item.h for item in st]),
                float(st[-1].y2),
            ]
            continue

        # 2) Attach as the next row below an existing aligned stack
        best_i = -1
        best_dy = 1e9
        for i, (sx1, sx2, h_ref, last_y2) in enumerate(stack_meta):
            last = stacks[i][-1]
            dy = ln.y2 - last_y2
            min_h_step = min(float(ln.h), h_ref)
            v_overlap = min(ln.y2, last.y2) - max(ln.y1, last.y1)
            if (
                dy < STACK_MIN_PITCH_MULT * min_h_step
                or dy > STACK_MAX_GAP_MULT * h_ref
                or v_overlap >= 0.35 * min(ln.h, last.h)
            ):
                continue
            if max(ln.h, h_ref) / max(1.0, min(ln.h, h_ref)) > STACK_HEIGHT_RATIO_MAX:
                continue
            overlap = min(ln.x2, sx2) - max(ln.x1, sx1)
            if overlap < STACK_MIN_X_OVERLAP * max(1.0, min(ln.w, sx2 - sx1)):
                continue
            if dy < best_dy:
                best_dy, best_i = dy, i

        if best_i >= 0:
            st = stacks[best_i]
            st.append(ln)
            stack_meta[best_i] = [
                float(min(item.x1 for item in st)),
                float(max(item.x2 for item in st)),
                _median_small([item.h for item in st]),
                float(ln.y2),
            ]
        else:
            stacks.append([ln])
            stack_meta.append([float(ln.x1), float(ln.x2), float(ln.h), float(ln.y2)])

    return stacks


def _split_paragraph_substacks(stack: list[_LineCandidate]) -> list[list[_LineCandidate]]:
    """Split a stack at large paragraph/section gaps to yield cleaner sub-stacks."""
    if len(stack) < MIN_STACK_LINES + 1:
        return []
    cut_thresh = SUBSTACK_SPLIT_GAP_MULT * max(1.0, _median_small([ln.h for ln in stack]))
    parts: list[list[_LineCandidate]] = []
    cur: list[_LineCandidate] = [stack[0]]
    for ln in stack[1:]:
        if (ln.y2 - cur[-1].y2) > cut_thresh:
            if len(cur) >= MIN_STACK_LINES:
                parts.append(cur)
            cur = [ln]
        else:
            cur.append(ln)
    if len(cur) >= MIN_STACK_LINES:
        parts.append(cur)
    return [] if (len(parts) == 1 and len(parts[0]) == len(stack)) else parts


def _find_dominant_pitch_mode(
    pitches: np.ndarray,
    candidates: np.ndarray,
    tolerance: float,
) -> tuple[float, np.ndarray, int]:
    best_cnt = 0
    best_center = 0.0
    best_mask = np.zeros(pitches.shape, dtype=bool)
    best_spread = 1e9
    for c in candidates:
        center = float(c)
        mask = np.abs(pitches - center) <= tolerance * center
        if not np.any(mask):
            continue
        for _ in range(2):
            new_center = float(np.median(pitches[mask]))
            new_mask = np.abs(pitches - new_center) <= tolerance * new_center
            if not np.any(new_mask):
                break
            center, mask = new_center, new_mask
        cnt = int(np.count_nonzero(mask))
        spread = float(np.mean(np.abs(pitches[mask] - center))) / max(1e-6, center)
        if (
            cnt > best_cnt
            or (cnt == best_cnt and center < best_center - 1e-3)
            or (cnt == best_cnt and abs(center - best_center) <= 1e-3 and spread < best_spread)
        ):
            best_cnt, best_center, best_mask, best_spread = cnt, center, mask, spread
    return best_center, best_mask, best_cnt


def _harmonic_mask(pitches: np.ndarray, p1: float, base_mask: np.ndarray, max_gap: float) -> np.ndarray:
    ratios = pitches / p1
    nearest_k = np.rint(ratios)
    return base_mask | (
        (nearest_k >= 2.0)
        & (nearest_k <= MAX_PITCH_HARMONIC)
        & (np.abs(ratios - nearest_k) <= HARMONIC_TOLERANCE)
        & (pitches <= max_gap)
    )


def _measure_spacing_regularity(
    stack: list[_LineCandidate],
    h_med: float,
) -> tuple[bool, float]:
    """Check if vertical pitches follow a base pitch p1 (allowing integer multiples 1..3 or a repeated p2)."""
    total_pairs = len(stack) - 1
    if total_pairs < MIN_REGULAR_PAIRS:
        return False, 0.0

    min_p = MIN_PITCH_MULT * h_med
    max_p = MAX_BASE_PITCH_MULT * h_med
    max_gap = STACK_MAX_GAP_MULT * h_med
    best_ok = False
    best_ratio = 0.0

    for ys in (
        np.fromiter((ln.y2 for ln in stack), dtype=np.float32, count=len(stack)),
        np.fromiter((ln.yc for ln in stack), dtype=np.float32, count=len(stack)),
    ):
        pitches = np.diff(ys)
        base_cands = pitches[(pitches >= min_p) & (pitches <= max_p)]
        if base_cands.size < MIN_REGULAR_PAIRS:
            continue

        # Dominant base pitch p1 (k=1) and its integer multiples k in {1, 2, 3}
        p1, in1, reg1 = _find_dominant_pitch_mode(pitches, base_cands, PITCH_TOLERANCE)
        if reg1 < MIN_REGULAR_PAIRS:
            continue
        base_ratio = reg1 / float(total_pairs)
        harm_mask = _harmonic_mask(pitches, p1, in1, max_gap)
        harm_ratio = int(np.count_nonzero(harm_mask)) / float(total_pairs)
        if base_ratio >= MIN_REGULAR_PAIR_RATIO or harm_ratio >= HARMONIC_MIN_PAIR_RATIO:
            eff_ratio = harm_ratio if harm_ratio >= HARMONIC_MIN_PAIR_RATIO else base_ratio
            best_ok = True
            if eff_ratio > best_ratio:
                best_ratio = eff_ratio

        # Optional repeated paragraph/item gap p2 alongside p1 (e.g., 2-line article lists)
        sec_cands = pitches[
            (~in1) & (pitches >= SECONDARY_MIN_SEP_RATIO * p1) & (pitches <= SECONDARY_MAX_MULT * h_med)
        ]
        if sec_cands.size < SECONDARY_MIN_PAIRS:
            continue
        _, bm2, _ = _find_dominant_pitch_mode(pitches, sec_cands, PITCH_TOLERANCE)
        bm2 = bm2 & (~in1)
        if int(np.count_nonzero(bm2)) < SECONDARY_MIN_PAIRS:
            continue
        comb_cnt = int(np.count_nonzero(harm_mask | bm2))
        comb_ratio = comb_cnt / float(total_pairs)
        if comb_cnt >= SECONDARY_MIN_TOTAL_PAIRS and comb_ratio >= SECONDARY_MIN_TOTAL_RATIO:
            eff_ratio = 0.92 * comb_ratio
            best_ok = True
            if eff_ratio > best_ratio:
                best_ratio = eff_ratio

    return best_ok, _clamp01(best_ratio)


def _measure_vertical_column_ink(glyph_mask: np.ndarray, work_h: int, work_w: int) -> int:
    ky = max(HORIZ_DILATE_MIN_PX, int(round(work_h * VERT_DILATE_HEIGHT_RATIO)))
    dilated = cv2.dilate(glyph_mask, np.ones((ky, 1), dtype=np.uint8))
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dilated, connectivity=4)
    if num_labels <= 1:
        return 0

    min_col_h = max(MIN_CHAR_HEIGHT_PX * MIN_VERT_COL_ASPECT, work_h * MIN_VERT_COL_HEIGHT_RATIO)
    max_col_w = max(MIN_CHAR_HEIGHT_PX + 2, int(round(work_h * MAX_VERT_COL_WIDTH_RATIO)))
    xs = stats[1:, cv2.CC_STAT_LEFT]
    ys = stats[1:, cv2.CC_STAT_TOP]
    ws = stats[1:, cv2.CC_STAT_WIDTH]
    hs = stats[1:, cv2.CC_STAT_HEIGHT]

    indices = np.flatnonzero(
        (hs >= min_col_h) & (ws >= MIN_CHAR_HEIGHT_PX) & (ws <= max_col_w) & (hs >= ws * MIN_VERT_COL_ASPECT)
    )
    total_ink = 0
    for x1, y1, w, h in zip(xs[indices].tolist(), ys[indices].tolist(), ws[indices].tolist(), hs[indices].tolist()):
        roi = glyph_mask[y1 : y1 + h, x1 : x1 + w]
        ink = int(np.count_nonzero(roi))
        fill = ink / float(max(1, w * h))
        if MIN_LINE_INK_FILL <= fill <= MAX_LINE_INK_FILL:
            v_trans = int(np.count_nonzero(roi[1:, :] != roi[:-1, :]))
            cells = max(1.0, h / float(max(1, w)))
            if (v_trans / float(max(1, w))) / cells >= MIN_LINE_TRANSITIONS_PER_CELL:
                total_ink += ink
    return total_ink


def _has_narrow_fixed_cells(stack: list[_LineCandidate], cols: np.ndarray, height: float, roi: np.ndarray) -> bool:
    """Distinguish a narrow monospace grid from square vertical type."""
    if len(stack) < 8 or len(cols) < 18 * height:
        return False
    gaps = [b.yc - a.yc for a, b in zip(stack, stack[1:])]
    pitch = _median_small(gaps)
    if not height <= pitch <= 2.5 * height:
        return False
    # Clipping can move the centre of one boundary row.
    outliers = [i for i, gap in enumerate(gaps) if abs(gap - pitch) > 0.15 * pitch]
    if outliers and (len(outliers) > 1 or outliers[0] not in (0, len(gaps) - 1)
                     or abs(gaps[outliers[0]] - pitch) > 0.35 * pitch):
        return False
    # A repeated cell leaves a spectral peak at its reciprocal width.
    # Reject stronger wide periods (including vertical column gutters)
    # so their second harmonic cannot masquerade as a narrow cell.
    # Zero padding reduces peak loss when the crop ends mid-cell.
    width = 2 * len(cols)
    spectrum = np.abs(np.fft.rfft(cols - cols.mean(), n=width))
    lo = max(1, int(np.ceil(width / min(0.80 * height, 0.62 * pitch))))
    hi = min(len(spectrum), int(width / (0.45 * height)) + 1)
    if lo >= hi:
        return False
    peak = spectrum[lo:hi].max()
    wide = spectrum[max(1, int(width / (3.5 * pitch))):lo]
    if peak < 0.09 * cols.sum() or peak <= wide.max(initial=0):
        return False
    # A narrow period can also come from repeated parts of Hangul syllables.
    # Check typical component width, ignoring dots and short strokes.
    stats = cv2.connectedComponentsWithStats(roi)[2][1:]
    widths = stats[stats[:, cv2.CC_STAT_HEIGHT] >= 0.45 * height, cv2.CC_STAT_WIDTH]
    return bool(widths.size and 0.40 * height <= np.median(widths) <= 0.70 * height)


def _evaluate_stack(
    stack: list[_LineCandidate],
    glyph_mask: np.ndarray,
    work_w: int,
) -> tuple[float, str]:
    if len(stack) < MIN_STACK_LINES:
        return 0.0, "few_lines"

    long_lines = sum(1 for ln in stack if ln.aspect >= LONG_LINE_ASPECT)
    if long_lines < MIN_LONG_LINES:
        return 0.0, "few_long_lines"

    sx1 = min(ln.x1 for ln in stack)
    sy1 = min(ln.y1 for ln in stack)
    sx2 = max(ln.x2 for ln in stack)
    sy2 = max(ln.y2 for ln in stack)
    stack_w = max(1, sx2 - sx1)
    if stack_w / float(work_w) < MIN_STACK_WIDTH_RATIO:
        return 0.0, "narrow_stack"

    med_aspect = _median_small([ln.aspect for ln in stack])
    if med_aspect < MIN_MEDIAN_LINE_ASPECT:
        return 0.0, "short_lines"

    width_fill = _median_small([ln.active_w / float(stack_w) for ln in stack])
    if width_fill < MIN_STACK_WIDTH_FILL:
        return 0.0, "uneven_width"

    heights = [ln.h for ln in stack]
    h_med = _median_small(heights)
    h_mad = _median_small([abs(h - h_med) for h in heights])
    h_disp = (1.4826 * h_mad) / max(1.0, h_med)
    if h_disp > MAX_HEIGHT_DISPERSION:
        return 0.0, "inconsistent_height"

    spacing_ok, best_reg_ratio = _measure_spacing_regularity(stack, h_med)
    if not spacing_ok:
        return 0.0, "irregular_spacing"

    # Directional anisotropy on the un-dilated glyph mask inside the stack bbox
    roi = glyph_mask[sy1:sy2, sx1:sx2]
    row_proj = roi.mean(axis=1, dtype=np.float32)
    col_proj = roi.mean(axis=0, dtype=np.float32)
    row_mean = float(row_proj.mean())
    col_mean = float(col_proj.mean())
    if row_mean <= 1e-3 or col_mean <= 1e-3:
        return 0.0, "empty_roi"

    row_mod = float(row_proj.std()) / (row_mean + 1e-6)
    col_mod = float(col_proj.std()) / (col_mean + 1e-6)
    if row_mod < MIN_ROW_MODULATION:
        return 0.0, "no_line_gutters"

    proj_aniso = row_mod / (col_mod + 1e-3)
    valley_adv = float(np.mean(row_proj < VALLEY_THRESHOLD_RATIO * row_mean)) - float(
        np.mean(col_proj < VALLEY_THRESHOLD_RATIO * col_mean)
    )
    if proj_aniso < MIN_PROJ_ANISOTROPY or valley_adv < MIN_VALLEY_ADVANTAGE:
        if not _has_narrow_fixed_cells(stack, col_proj, h_med, roi):
            return 0.0, "vertical_dominant"

    line_factor = _clamp01((long_lines - (MIN_LONG_LINES - 1)) / 5.0)
    height_factor = _clamp01(1.0 - (h_disp / max(1e-6, MAX_HEIGHT_DISPERSION)))
    spacing_factor = _clamp01((best_reg_ratio - 0.35) / 0.55)
    aspect_factor = _clamp01((med_aspect - 4.0) / 10.0)
    aniso_factor = (
        0.65 * _clamp01((proj_aniso - 1.0) / 1.5)
        + 0.35 * _clamp01((valley_adv - MIN_VALLEY_ADVANTAGE) / 0.30)
    )
    score = (
        0.25 * line_factor
        + 0.20 * height_factor
        + 0.25 * spacing_factor
        + 0.10 * aspect_factor
        + 0.20 * aniso_factor
    )
    return score, "horizontal_text_stack"


def _evaluate_polarity(fg: np.ndarray, work_h: int, work_w: int) -> ModeChoice:
    total_px = work_h * work_w
    fg_px = int(np.count_nonzero(fg))
    if fg_px < int(total_px * MIN_FOREGROUND_RATIO):
        return ModeChoice(document=False, score=0.0, reason="low_foreground")
    if fg_px > int(total_px * MAX_FOREGROUND_RATIO):
        return ModeChoice(document=False, score=0.0, reason="excessive_noise")

    glyph_mask = _extract_glyph_mask(fg, work_h, work_w)
    if glyph_mask is None:
        return ModeChoice(document=False, score=0.0, reason="few_glyph_candidates")

    lines = _extract_horizontal_lines(glyph_mask, work_h, work_w)
    if len(lines) < MIN_STACK_LINES:
        return ModeChoice(document=False, score=0.0, reason="few_horizontal_lines")

    qualifying = [st for st in _group_line_stacks(lines) if len(st) >= MIN_STACK_LINES]
    if not qualifying:
        return ModeChoice(document=False, score=0.0, reason="no_aligned_stack")

    candidates: list[list[_LineCandidate]] = []
    for stack in qualifying:
        candidates.append(stack)
        candidates.extend(_split_paragraph_substacks(stack))

    best_score = 0.0
    best_reason = "weak_stack"
    best_stack: list[_LineCandidate] | None = None
    for stack in candidates:
        score, reason = _evaluate_stack(stack, glyph_mask, work_w)
        if score > best_score or (best_score == 0.0 and best_reason == "weak_stack"):
            best_score, best_reason, best_stack = score, reason, stack

    if best_score >= DOCUMENT_SCORE_THRESHOLD and best_stack is not None:
        vert_col_ink = _measure_vertical_column_ink(glyph_mask, work_h, work_w)
        stack_ink = sum(ln.ink for ln in best_stack)
        if vert_col_ink > VERT_DOMINANCE_RATIO * max(1, stack_ink):
            penalty = min(0.5, 0.25 * (vert_col_ink / float(max(1, stack_ink)) - VERT_DOMINANCE_RATIO + 1.0))
            best_score = max(0.0, best_score - penalty)
            if best_score < DOCUMENT_SCORE_THRESHOLD:
                best_reason = "vertical_page_dominant"

    is_doc = best_score >= DOCUMENT_SCORE_THRESHOLD
    if not is_doc and best_reason == "horizontal_text_stack":
        best_reason = "below_threshold"
    return ModeChoice(document=is_doc, score=round(best_score, 4), reason=best_reason)


def choose_document_mode(bgr_img: np.ndarray) -> ModeChoice:
    """Choose document (True) vs. comic (False) mode from image statistics alone."""
    gray = _to_working_gray(bgr_img)
    if gray is None:
        return ModeChoice(document=False, score=0.0, reason="empty_or_tiny")

    work_h, work_w = gray.shape
    k = max(LOCAL_BG_MIN_KERNEL, int(round(work_h * LOCAL_BG_HEIGHT_RATIO)) | 1)
    local_mean = cv2.blur(gray, (k, k))

    dark_diff = cv2.subtract(local_mean, gray)
    _, dark_fg = cv2.threshold(dark_diff, CONTRAST_THRESHOLD, 255, cv2.THRESH_BINARY)
    dark_choice = _evaluate_polarity(dark_fg, work_h, work_w)
    if dark_choice.document:
        return dark_choice

    light_diff = cv2.subtract(gray, local_mean)
    _, light_fg = cv2.threshold(light_diff, CONTRAST_THRESHOLD, 255, cv2.THRESH_BINARY)
    light_choice = _evaluate_polarity(light_fg, work_h, work_w)

    if light_choice.score > dark_choice.score:
        return light_choice
    if dark_choice.score > 0.0 or light_choice.reason == "low_foreground":
        return dark_choice
    return light_choice if dark_choice.reason == "low_foreground" else dark_choice
