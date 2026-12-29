"""RapidOCR adapter for screen text and mixed-language comic crops."""
from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np

from .acceleration import directml_device_id
from .common import (
    DetectedBlock, _clamp_box, _has_meaningful_text, _has_translatable_screen_text,
    _sample_ink_color, _sort_reading_order,
)


_DML_REC_MAX_PIXELS = 500_000


class _DmlRecSession:
    def __init__(self, session):
        self._session = session

    def __getattr__(self, name):
        return getattr(self._session, name)

    def run(self, output_names, input_feed, *args, **kwargs):
        # Split after padding to limit DirectML workspace without changing line widths.
        (name, images), = input_feed.items()
        batch, _, height, width = images.shape
        step = max(1, _DML_REC_MAX_PIXELS // (height * width))
        if batch <= step:
            return self._session.run(output_names, input_feed, *args, **kwargs)

        chunks = []
        for start in range(0, batch, step):
            rows = images[start:start + step]
            outputs = self._session.run(output_names, {name: rows}, *args, **kwargs)
            if not outputs or any(output.shape[0] != len(rows) for output in outputs):
                raise ValueError("Unexpected DirectML recognition output batch")
            chunks.append(outputs)
        return [np.concatenate(parts, axis=0) for parts in zip(*chunks, strict=True)]


def _rapidocr_params_for_language(source_language: str) -> dict[str, object]:
    try:
        import truststore
        truststore.inject_into_ssl()
    except Exception:
        pass

    from rapidocr import LangRec, ModelType, OCRVersion

    if "한국어" in source_language:
        return {
            "Rec.lang_type": LangRec.KOREAN,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
        }
    if "러시아어" in source_language:
        return {
            "Rec.lang_type": LangRec.CYRILLIC,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
        }
    if "태국어" in source_language:
        return {
            "Rec.lang_type": LangRec.TH,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
        }
    if "아랍어" in source_language:
        return {
            "Rec.lang_type": LangRec.ARABIC,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
        }
    # Bundled PP-OCRv6 unified multilingual model covers EN, CH (Simp/Trad), JP, and 45+ Latin/European languages
    return {
        "Rec.lang_type": LangRec.CH,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Rec.model_type": ModelType.SMALL,
    }


def _has_cleartype_fringe(delta: np.ndarray, far: np.ndarray) -> bool:
    """Check whether channel offsets correlate with horizontal stroke gradients."""
    inner = far[:, 1:-1]
    if not inner.any():
        return False
    channels = cv2.split(delta)
    peaks = [np.abs(channel).max() for channel in channels]
    for a, b in ((2, 0), (2, 1), (1, 0)):
        if min(peaks[a], peaks[b]) < 40:
            continue
        # Match channel amplitudes before measuring the subpixel shift.
        u, v = channels[a], channels[b]
        v = v * float((u * v).sum() / max(1.0, (v * v).sum()))
        residual = (u - v)[:, 1:-1]
        if (residual[inner] ** 2).mean() <= 36:
            continue
        combined = u + v
        gradient = combined[:, 2:] - combined[:, :-2]
        norm = float(np.sqrt((residual ** 2).sum() * (gradient ** 2).sum()))
        if norm and abs(float((residual * gradient).sum())) / norm >= 0.4:
            return True
    return False


def _cleartype_ink_color(crop: np.ndarray) -> tuple[int, int, int] | None:
    """Recover ink from stroke interiors only for lines with ClearType fringing."""
    if not crop.size or crop.shape[1] < 8:
        return None
    border = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    background = np.median(border.astype(np.float32), axis=0)
    delta = crop - background
    blue, green, red = cv2.split(np.abs(delta))
    far = (blue > 40) | (green > 40) | (red > 40)
    if np.count_nonzero(far) < 20 or not _has_cleartype_fringe(delta, far):
        return None

    padded = cv2.copyMakeBorder(far.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
    pixels = delta[far]
    edge = np.median(delta[far & (distance < 1.2)], axis=0)
    gap = np.linalg.norm(pixels - edge, axis=1)
    fill = np.median(pixels[gap >= 0.85 * np.percentile(gap, 97)], axis=0)
    # An outline and its fill point in different directions from the background.
    outlined = float(edge @ fill) < 0.3 * np.linalg.norm(edge) * np.linalg.norm(fill)
    if outlined:
        direction = fill - edge
        projection = (pixels - edge) @ direction / float(direction @ direction)
        samples = pixels[projection >= 0.8 * np.percentile(projection, 97)]
        if not samples.size:
            return None
    else:
        # Prefer local distance maxima near the centers of thick strokes.
        maxima = cv2.dilate(distance, np.ones((3, 3), dtype=np.uint8))
        ridge = far & (distance >= maxima - 1e-3) & (distance >= np.percentile(distance[far], 60))
        samples = delta[ridge] if np.count_nonzero(ridge) >= 8 else pixels
        direction = np.median(samples, axis=0)

    low, high = np.percentile(samples, [10, 90], axis=0)
    ink = np.clip(background + np.where(direction >= 0, high, low), 0, 255).astype(int)
    if outlined and np.max(np.abs(ink - background)) < 60:
        return None
    return int(ink[2]), int(ink[1]), int(ink[0])


def _extract_stroke_mask_and_colors(
    bgr_img: np.ndarray, poly: np.ndarray
) -> tuple[np.ndarray, tuple[int, int, int], tuple[int, int, int]]:
    """Estimate foreground/background colors and text-stroke mask inside a detected line polygon."""
    h, w = bgr_img.shape[:2]
    pts = np.round(poly).astype(np.int32).reshape(-1, 2)
    if not pts.size:
        return np.zeros((0, 0), dtype=np.uint8), (15, 15, 15), (255, 255, 255)
    x1, y1 = max(0, int(pts[:, 0].min()) - 2), max(0, int(pts[:, 1].min()) - 2)
    x2, y2 = min(w, int(pts[:, 0].max()) + 2), min(h, int(pts[:, 1].max()) + 2)
    if x2 <= x1 or y2 <= y1:
        return np.zeros((0, 0), dtype=np.uint8), (15, 15, 15), (255, 255, 255)

    crop = bgr_img[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    poly_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    shifted = pts - np.array([[x1, y1]], dtype=np.int32)
    cv2.fillPoly(poly_mask, [shifted], 255)

    # Sample border ring of crop to detect background luminance
    border_pixels = np.concatenate(
        [gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]]
    )
    bg_lum = float(np.median(border_pixels)) if border_pixels.size else 255.0

    thresh_mode = cv2.THRESH_BINARY if bg_lum < 127.0 else cv2.THRESH_BINARY_INV
    _, bin_strokes = cv2.threshold(gray, 0, 255, thresh_mode | cv2.THRESH_OTSU)
    stroke_mask = cv2.bitwise_and(bin_strokes, poly_mask)

    # Fallback if Otsu produced almost nothing or swallowed almost everything
    ratio = float(np.count_nonzero(stroke_mask)) / max(1, np.count_nonzero(poly_mask))
    if ratio < 0.04 or ratio > 0.85:
        stroke_mask = poly_mask.copy()

    fg_pixels = crop[stroke_mask > 0]
    bg_pixels = crop[(poly_mask > 0) & (stroke_mask == 0)]
    if fg_pixels.size:
        fg_bgr = np.median(fg_pixels, axis=0)
        fg_rgb = _cleartype_ink_color(crop) or _sample_ink_color(
            crop, stroke_mask, (int(fg_bgr[2]), int(fg_bgr[1]), int(fg_bgr[0]))
        )
    else:
        fg_rgb = (245, 245, 245) if bg_lum < 127.0 else (15, 15, 15)

    if bg_pixels.size:
        bg_bgr = np.median(bg_pixels, axis=0)
        bg_rgb = (int(bg_bgr[2]), int(bg_bgr[1]), int(bg_bgr[0]))
    else:
        bg_rgb = (int(bg_lum), int(bg_lum), int(bg_lum))

    return stroke_mask, fg_rgb, bg_rgb


def _group_vertical_columns(columns: list[DetectedBlock]) -> list[DetectedBlock]:
    """Join adjacent, top-aligned columns of the same vertical text block."""
    groups: list[DetectedBlock] = []
    last_columns: list[DetectedBlock] = []
    for column in sorted(columns, key=lambda b: -(b.xyxy[0] + b.xyxy[2])):
        x1, y1, x2, y2 = column.xyxy
        width = x2 - x1
        best = None
        for index, previous in enumerate(last_columns):
            px1, py1, px2, py2 = previous.xyxy
            prev_width = px2 - px1
            scale = min(width, prev_width)
            center_gap = (px1 + px2 - x1 - x2) / 2
            top_gap = abs(y1 - py1)
            overlap = min(y2, py2) - max(y1, py1)
            if (
                max(width, prev_width) <= 1.7 * scale
                and 0.35 * scale <= center_gap <= 1.5 * scale
                and top_gap <= 0.8 * scale
                and overlap >= 0.65 * min(y2 - y1, py2 - py1)
            ):
                candidate = (center_gap + top_gap, index)
                if best is None or candidate < best:
                    best = candidate

        if best is None:
            groups.append(DetectedBlock(
                column.xyxy, column.lines.copy(), True, column.fg_rgb, column.bg_rgb, column.text,
            ))
            last_columns.append(column)
            continue

        _, index = best
        group = groups[index]
        gx1, gy1, gx2, gy2 = group.xyxy
        group.xyxy = (min(x1, gx1), min(y1, gy1), max(x2, gx2), max(y2, gy2))
        group.lines.extend(column.lines)
        group.text += "\n" + column.text
        last_columns[index] = column

    return groups


_LOG_TIME = re.compile(
    r"^[\[［(（【]?\s*(?:(?:\d{2}|\d{4})[-/.]\d{1,2}[-/.]\d{1,2}[\sT]*|\d{1,2}[-/]\d{1,2}\s+)?"
    r"(?:[01]?\d|2[0-3])\s*[:：]\s*[0-5]\d(?!\d)"
    r"(?!(?:\s*[:：]\s*[0-5]\d)?(?:부터|까지|에|から|まで|より|に))"
)
_LOG_TAG = re.compile(r"^[\[［【(]([^\]］】]{1,20})[\]］】]")
_LOG_LEVEL = re.compile(r"^(?:TRACE|DEBUG|INF[O0o]|WARN(?:ING)?|ERR[O0o]R|FATAL|CRITICAL)\b")
_LOG_NAME = re.compile(r"^([^\s:：,.。、]{1,16})\s*[:：](?![/\\])\s*\S")


def _log_kind(text: str) -> str | None:
    if _LOG_TIME.match(text):
        return "time"
    tag = _LOG_TAG.match(text)
    if tag and any(c.isalpha() for c in tag[1]):
        return "tag"
    if _LOG_LEVEL.match(text):
        return "level"
    name = _LOG_NAME.match(text)
    if name and any(c.isalpha() for c in name[1]):
        return "name"
    return None


def _log_starts(texts: list[str]) -> list[int]:
    starts = {0}
    kinds = [_log_kind(text) for text in texts]
    minimum = 3 if kinds and kinds[0] and kinds.count(None) <= 1 else 4
    for kind in ("time", "tag", "level", "name"):
        indices = [i for i, value in enumerate(kinds) if value == kind]
        if len(indices) < minimum:
            continue
        if kind == "name":
            names = {_LOG_NAME.match(texts[i])[1].casefold() for i in indices}
            if len(names) == len(indices):
                continue
        starts.update(indices)
        starts.update(i for i, value in enumerate(kinds) if value in ("time", "tag", "level"))

    # Identical messages can also begin in the middle of a paragraph.
    first = 0
    for i, text in enumerate(texts):
        if text != texts[first]:
            first = i
        elif i - first >= 2 and len(text) >= 8:
            starts.update(range(i - 2, min(i + 2, len(texts))))
    return sorted(starts)


def _group_rapidocr_lines(
    line_items: list[tuple[tuple[int, int, int, int], np.ndarray, str, tuple[int, int, int], tuple[int, int, int]]],
    img_h: int,
    source_language: str,
) -> list[DetectedBlock]:
    """Merge nearby horizontal lines into coherent paragraph/dialog blocks."""
    if not line_items:
        return []

    sorted_items = sorted(line_items, key=lambda item: (item[0][1], item[0][0]))
    groups: list[list[tuple]] = []

    for item in sorted_items:
        x1, y1, x2, y2 = item[0]
        best = None
        for index, group in enumerate(groups):
            previous = group[-1]
            px1, py1, px2, py2 = previous[0]
            size = min(y2 - y1, py2 - py1)
            if max(y2 - y1, py2 - py1) > 1.6 * size:
                continue
            colors_match = all(
                max(abs(a - b) for a, b in zip(current, prior)) <= 45
                for current, prior in zip(item[3:5], previous[3:5])
            )
            if not colors_match:
                continue

            center_gap = abs((y1 + y2 - py1 - py2) / 2)
            side_gap = max(x1 - px2, px1 - x2)
            same_line = center_gap <= 0.35 * size and -0.3 * size <= side_gap <= 0.35 * size
            overlap = min(x2, px2) - max(x1, px1)
            next_line = (
                abs(x1 - px1) <= 0.4 * size
                and -0.15 * size <= y1 - py2 <= 0.4 * size
                and overlap >= 0.65 * min(x2 - x1, px2 - px1)
            )
            if same_line or next_line:
                distance = center_gap + max(0, side_gap) if same_line else center_gap + abs(x1 - px1)
                candidate = (not same_line, distance, index)
                if best is None or candidate < best:
                    best = candidate

        if best is None:
            groups.append([item])
        else:
            groups[best[2]].append(item)

    blocks: list[DetectedBlock] = []
    for grp in groups:
        # Merge fragments on the same line in x order, keeping separate lines in y order.
        rows: list[list[tuple]] = []
        for item in sorted(grp, key=lambda entry: (entry[0][1] + entry[0][3]) / 2):
            _, top, _, bottom = item[0]
            if rows:
                _, row_top, _, row_bottom = rows[-1][0][0]
                size = min(bottom - top, row_bottom - row_top)
                if abs(top + bottom - row_top - row_bottom) <= 0.7 * size:
                    rows[-1].append(item)
                    continue
            rows.append([item])
        for row in rows:
            row.sort(key=lambda entry: entry[0][0])
        starts = [0]
        if len(rows) >= 3:
            starts = _log_starts([" ".join(g[2].strip() for g in row).strip() for row in rows])
        bx1 = min(g[0][0] for g in grp)
        bx2 = max(g[0][2] for g in grp)
        paragraph_lines = [g[1] for g in grp] if len(starts) > 1 else None
        for start, end in zip(starts, starts[1:] + [len(rows)]):
            grp_sorted = [item for row in rows[start:end] for item in row]
            by1 = min(g[0][1] for g in grp_sorted)
            by2 = max(g[0][3] for g in grp_sorted)
            text = " ".join(g[2].strip() for g in grp_sorted if g[2].strip())
            if not _has_meaningful_text(text):
                continue
            fg_rgb = grp_sorted[0][3]
            bg_rgb = grp_sorted[0][4]
            blocks.append(
                DetectedBlock(
                    xyxy=(bx1, by1, bx2, by2),
                    lines=[g[1] for g in grp_sorted],
                    paragraph_lines=paragraph_lines,
                    vertical=False,
                    fg_rgb=fg_rgb,
                    bg_rgb=bg_rgb,
                    text=text,
                )
            )

    return _sort_reading_order(blocks, img_h, source_language)


class RapidOCREngine:
    """Multilingual OCR & general text detector powered by RapidOCR (PP-OCRv5/v6 ONNX)."""

    def __init__(self, source_language: str = "자동 (영·중·일·유럽어)", *, fast_detection: bool = False,
                 comic_crops: bool = False, medium_models: tuple[Path, Path] | None = None) -> None:
        from rapidocr import RapidOCR

        self.source_language = source_language
        params = _rapidocr_params_for_language(source_language)
        if medium_models is not None:
            from rapidocr import ModelType, OCRVersion
            if params["Rec.ocr_version"] != OCRVersion.PPOCRV6:
                raise ValueError("Medium OCR is not supported for this source language")
            params.update({
                "Det.model_type": ModelType.MEDIUM, "Rec.model_type": ModelType.MEDIUM,
                "Det.model_path": str(medium_models[0]), "Rec.model_path": str(medium_models[1]),
            })
        params["EngineConfig.onnxruntime.intra_op_num_threads"] = min(8, max(1, (os.cpu_count() or 2) // 2))
        self._comic_crops = comic_crops
        if comic_crops:
            params.update({"Det.limit_side_len": 768, "Det.limit_type": "max"})
        elif fast_detection:
            params.update({"Det.limit_side_len": 960, "Det.limit_type": "max"})
        self._engine = RapidOCR(params=params)
        self._comic_sessions = None
        self._general_sessions = []
        self.directml_lost = False
        self.reset_comic_timings()

    def reset_comic_timings(self) -> None:
        self.comic_timings = dict(ocr_gpu=0.0, ocr_cpu=0.0, ocr_gpu_blocks=0, ocr_cpu_blocks=0)

    def get_comic_timings(self) -> dict[str, float]:
        return self.comic_timings.copy()

    def prepare_gpu(self) -> None:
        """Prepare the relevant DirectML sessions while retaining CPU fallback."""
        from onnxruntime import ExecutionMode, InferenceSession, SessionOptions

        device_id = directml_device_id()
        if device_id is None:
            return
        try:
            recognizer = self._engine._load_rec_model().session
            sessions = [recognizer]
            if not self._comic_crops:
                sessions.append(self._engine._load_det_model().session)
            prepared = []
            for wrapper in sessions:
                cpu = wrapper.session
                options = SessionOptions()
                options.enable_mem_pattern = False
                options.execution_mode = ExecutionMode.ORT_SEQUENTIAL
                # Construction may fail after allocating a native session.
                self.directml_lost = True
                gpu = InferenceSession(
                    cpu._model_path, sess_options=options,
                    providers=[("DmlExecutionProvider", {"device_id": device_id}), "CPUExecutionProvider"],
                )
                if gpu.get_providers()[0] != "DmlExecutionProvider":
                    return
                gpu.disable_fallback()
                if wrapper is recognizer:
                    gpu = _DmlRecSession(gpu)
                prepared.append((wrapper, cpu, gpu))
            if self._comic_crops:
                wrapper, cpu, gpu = prepared[0]
                wrapper.session = gpu
                try:
                    self._engine.recognize_txt([np.full((48, 160, 3), 255, dtype=np.uint8)] * 6)
                finally:
                    wrapper.session = cpu
                self._comic_sessions = (cpu, gpu)
            else:
                self._general_sessions = prepared
            self.directml_lost = False
        except Exception:
            logging.getLogger(__name__).warning("DirectML OCR initialization failed", exc_info=True)

    @property
    def directml_active(self) -> bool:
        return self.general_gpu_active or self.comic_gpu_active

    @property
    def general_gpu_active(self) -> bool:
        return bool(self._general_sessions)

    def _recognize_general_image(self, image: np.ndarray):
        if self._general_sessions:
            sessions = self._general_sessions
            try:
                for wrapper, _, gpu in sessions:
                    wrapper.session = gpu
                return self._engine(image, use_det=True, use_cls=False, use_rec=True)
            except Exception:
                logging.getLogger(__name__).warning("DirectML OCR failed, reverting to CPU", exc_info=True)
                self.directml_lost = True
                self._general_sessions = []
            finally:
                for wrapper, cpu, _ in sessions:
                    wrapper.session = cpu
            del sessions, gpu, _
        return self._engine(image, use_det=True, use_cls=False, use_rec=True)

    def _recognize_comic_lines(self, image: np.ndarray, blocks: list[DetectedBlock]) -> set[int]:
        if self._comic_sessions is None:
            return set()
        crops = []
        ranges = {}
        h, w = image.shape[:2]
        for index, block in enumerate(blocks):
            if block.vertical or not block.lines:
                continue
            lines = sorted(block.lines, key=lambda line: tuple(np.mean(line.reshape(-1, 2), axis=0)[::-1]))
            line_crops = []
            for line in lines:
                points = line.reshape(-1, 2)
                x1, y1, x2, y2 = _clamp_box(
                    points[:, 0].min() - 3, points[:, 1].min() - 3,
                    points[:, 0].max() + 3, points[:, 1].max() + 3, w, h,
                )
                if y2 - y1 < 8 or x2 - x1 < y2 - y1:
                    break
                line_crops.append(image[y1:y2, x1:x2])
            if len(line_crops) == len(lines):
                ranges[index] = range(len(crops), len(crops) + len(line_crops))
                crops.extend(line_crops)

        if not crops:
            return set()
        recognizer = self._engine.text_rec
        cpu, gpu = self._comic_sessions
        try:
            recognizer.session.session = gpu
            result = self._engine.recognize_txt(crops)
            texts, scores = result.txts, result.scores
            if texts is None or scores is None or len(texts) != len(crops) or len(scores) != len(crops):
                return set()
        except Exception:
            logging.getLogger(__name__).warning("DirectML OCR failed, reverting to CPU", exc_info=True)
            self.directml_lost = True
            self._comic_sessions = None
            return set()
        finally:
            recognizer.session.session = cpu

        recognized = set()
        for index, positions in ranges.items():
            if all(scores[pos] >= 0.80 and _has_meaningful_text(texts[pos]) for pos in positions):
                blocks[index].text = " ".join(texts[pos].strip() for pos in positions)
                recognized.add(index)
        return recognized

    @property
    def comic_gpu_active(self) -> bool:
        return self._comic_sessions is not None

    def recognize_blocks(self, bgr_img: np.ndarray, blocks: list[DetectedBlock]) -> list[DetectedBlock]:
        """Recognize text inside ComicTextDetector blocks using RapidOCR."""
        started = time.perf_counter()
        if self._comic_sessions is not None:
            recognized = self._recognize_comic_lines(bgr_img, blocks)
            self.comic_timings["ocr_gpu"] += (time.perf_counter() - started) * 1000
        else:
            recognized = set()
        self.comic_timings["ocr_gpu_blocks"] += len(recognized)
        self.comic_timings["ocr_cpu_blocks"] += len(blocks) - len(recognized)
        started = time.perf_counter()
        h, w = bgr_img.shape[:2]
        for index, blk in enumerate(blocks):
            if index in recognized:
                continue
            x1, y1, x2, y2 = _clamp_box(
                blk.xyxy[0] - 6, blk.xyxy[1] - 6, blk.xyxy[2] + 6, blk.xyxy[3] + 6, w, h
            )
            crop = bgr_img[y1:y2, x1:x2]
            det_crop = crop
            if self._comic_crops:
                height, width = crop.shape[:2]
                scale = min(2.0, 768 / max(height, width))
                if scale > 1:
                    det_crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            res = self._engine(det_crop, use_det=True, use_cls=False, use_rec=True)
            txts = getattr(res, "txts", None) or ()
            boxes = getattr(res, "boxes", None)

            if txts and boxes is not None and len(boxes) == len(txts):
                paired = sorted(
                    zip(boxes, txts),
                    key=lambda pair: (float(np.mean(pair[0][:, 1])), float(np.mean(pair[0][:, 0]))),
                )
                joined = " ".join(str(t).strip() for _, t in paired if str(t).strip())
            elif txts:
                joined = " ".join(str(t).strip() for t in txts if str(t).strip())
            else:
                rec_only = self._engine(crop, use_det=False, use_cls=False, use_rec=True)
                rec_txts = getattr(rec_only, "txts", None) or ()
                joined = " ".join(str(t).strip() for t in rec_txts if str(t).strip())

            blk.text = joined

        if len(recognized) < len(blocks):
            self.comic_timings["ocr_cpu"] += (time.perf_counter() - started) * 1000
        return [b for b in blocks if _has_meaningful_text(b.text)]

    def detect_and_recognize_general(
        self, bgr_img: np.ndarray
    ) -> tuple[np.ndarray, list[DetectedBlock]]:
        """Detect & recognize text anywhere on screen (UI, games, articles, comics)."""
        h, w = bgr_img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        # Give small captures more pixels for detection while bounding the extra work.
        scale = 2 if min(h, w) < 540 and max(h, w) <= 900 else 1
        ocr_frame = bgr_img
        if scale > 1:
            ocr_frame = cv2.resize(bgr_img, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
        res = self._recognize_general_image(ocr_frame)

        boxes = getattr(res, "boxes", None)
        txts = getattr(res, "txts", None) or ()
        scores = getattr(res, "scores", None) or ()
        if boxes is None or not txts:
            return mask, []

        line_items = []
        vertical_columns: list[DetectedBlock] = []
        for idx, (poly, txt) in enumerate(zip(boxes, txts)):
            text = str(txt).strip()
            score = float(scores[idx]) if idx < len(scores) else 1.0
            if score < 0.45 or not _has_translatable_screen_text(text):
                continue

            pts = np.round(poly / scale).astype(np.int32).reshape(-1, 2)
            x1, y1, x2, y2 = _clamp_box(pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max(), w, h)
            if (x2 - x1) < 8 or (y2 - y1) < 8:
                continue

            # OCR can return a single spurious character for text clipped by the capture edge.
            if score < 0.65 and min(x1, y1, w - x2, h - y2) <= 2:
                continue

            stroke_mask, fg_rgb, bg_rgb = _extract_stroke_mask_and_colors(bgr_img, pts)
            mx1, my1 = max(0, int(pts[:, 0].min()) - 2), max(0, int(pts[:, 1].min()) - 2)
            mx2, my2 = min(w, mx1 + stroke_mask.shape[1]), min(h, my1 + stroke_mask.shape[0])
            if mx2 > mx1 and my2 > my1:
                mask[my1:my2, mx1:mx2] = np.maximum(
                    mask[my1:my2, mx1:mx2], stroke_mask[: my2 - my1, : mx2 - mx1]
                )

            box = (x1, y1, x2, y2)
            if y2 - y1 >= 1.6 * (x2 - x1):
                vertical_columns.append(DetectedBlock(box, [pts], True, fg_rgb, bg_rgb, text))
            else:
                line_items.append((box, pts, text, fg_rgb, bg_rgb))

        blocks = _group_rapidocr_lines(line_items, h, self.source_language)
        blocks.extend(_group_vertical_columns(vertical_columns))
        return mask, _sort_reading_order(blocks, h, self.source_language)
