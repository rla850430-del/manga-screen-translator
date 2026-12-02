from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import sys
import time
import types
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from app.config import MODELS_DIR, THIRD_PARTY_DIR


@dataclass
class DetectedBlock:
    xyxy: tuple[int, int, int, int]
    lines: list[np.ndarray]
    vertical: bool
    fg_rgb: tuple[int, int, int]
    bg_rgb: tuple[int, int, int]
    text: str = ""


@contextlib.contextmanager
def _unsafe_torch_load_ctx():
    """Allow loading legacy YOLOv5/CTD checkpoints under PyTorch >= 2.6."""
    orig_load = torch.load

    def _patched_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    torch.load = _patched_load
    try:
        yield
    finally:
        torch.load = orig_load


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


class ComicTextDetectorEngine:
    """Wrapper around dmMaze/comic-text-detector."""

    def __init__(
        self,
        model_path: Path | None = None,
        device: str | None = None,
        input_size: int = 1024,
    ) -> None:
        self.model_path = model_path or (MODELS_DIR / "comictextdetector.pt")
        if not self.model_path.exists():
            raise FileNotFoundError(f"텍스트 감지기 모델을 찾을 수 없습니다: {self.model_path}")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ctd_dir = str(THIRD_PARTY_DIR / "comic_text_detector")
        if ctd_dir not in sys.path:
            sys.path.insert(0, ctd_dir)

        if "torchsummary" not in sys.modules:
            sys.modules["torchsummary"] = types.SimpleNamespace(summary=lambda *a, **k: None)
        if "wandb" not in sys.modules:
            sys.modules["wandb"] = types.SimpleNamespace(init=lambda *a, **k: None)

        for alias, target in (
            ("bool8", np.bool_),
            ("float_", np.float64),
            ("int_", np.int64),
            ("unicode_", np.str_),
        ):
            if not hasattr(np, alias):
                setattr(np, alias, target)

        from inference import TextDetector  # type: ignore
        from utils.textmask import REFINEMASK_INPAINT  # type: ignore

        self._refine_mode = REFINEMASK_INPAINT
        with _unsafe_torch_load_ctx():
            self._detector = TextDetector(
                model_path=str(self.model_path),
                input_size=input_size,
                device=self.device,
                act="leaky",
            )

    def detect(
        self, bgr_img: np.ndarray, source_language: str = "일본어 (만화 세로/가로)", *,
        refine_text_mask: bool = True,
    ) -> tuple[np.ndarray, list[DetectedBlock]]:
        h, w = bgr_img.shape[:2]
        _mask, mask_refined, blk_list = self._detector(
            bgr_img,
            refine_mode=self._refine_mode,
            keep_undetected_mask=refine_text_mask,
            refine_text_mask=refine_text_mask,
        )

        blocks: list[DetectedBlock] = []
        for blk in blk_list:
            xyxy = _clamp_box(*blk.xyxy, w=w, h=h)
            if (xyxy[2] - xyxy[0]) < 10 or (xyxy[3] - xyxy[1]) < 10:
                continue
            fg = (
                int(np.clip(getattr(blk, "fg_r", 0), 0, 255)),
                int(np.clip(getattr(blk, "fg_g", 0), 0, 255)),
                int(np.clip(getattr(blk, "fg_b", 0), 0, 255)),
            )
            bg = (
                int(np.clip(getattr(blk, "bg_r", 255), 0, 255)),
                int(np.clip(getattr(blk, "bg_g", 255), 0, 255)),
                int(np.clip(getattr(blk, "bg_b", 255), 0, 255)),
            )
            lines = [np.asarray(line, dtype=np.int32) for line in getattr(blk, "lines", [])]
            # Detector color attributes are often unset. Read the original screenshot
            # using its text segmentation mask instead.
            x1, y1, x2, y2 = xyxy
            ink_mask = mask_refined if mask_refined is not None else _mask
            if ink_mask is not None and ink_mask.shape[:2] == (h, w):
                local_mask = ink_mask[y1:y2, x1:x2]
                if local_mask.ndim == 2:
                    fg = _sample_ink_color(bgr_img[y1:y2, x1:x2], local_mask, fg)

            blocks.append(
                DetectedBlock(
                    xyxy=xyxy,
                    lines=lines,
                    vertical=bool(getattr(blk, "vertical", False)),
                    fg_rgb=fg,
                    bg_rgb=bg,
                )
            )

        blocks = _sort_reading_order(blocks, h, source_language)
        if mask_refined is None:
            mask_refined = np.zeros((h, w), dtype=np.uint8)
        return mask_refined, blocks


class MangaOCREngine:
    """Wrapper around kha-white/manga-ocr for vertical & horizontal Japanese manga text."""

    def __init__(self, device: str | None = None) -> None:
        from manga_ocr import MangaOcr

        force_cpu = device == "cpu" if device else (not torch.cuda.is_available())
        self._mocr = MangaOcr(force_cpu=force_cpu)
        self._recognized: OrderedDict[tuple[tuple[int, int], bytes], str] = OrderedDict()

    @property
    def device(self) -> str:
        return self._mocr.model.device.type

    def recognize_blocks(self, bgr_img: np.ndarray, blocks: list[DetectedBlock]) -> list[DetectedBlock]:
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        parts: list[list[str]] = [[] for _ in blocks]
        crops: list[tuple[int, Image.Image]] = []
        for index, block in enumerate(blocks):
            if len(block.lines) <= 1:
                continue
            axis = 0 if block.vertical else 1
            ordered_lines = sorted(
                block.lines,
                key=lambda poly: float(np.mean(poly.reshape(-1, 2)[:, axis])),
                reverse=block.vertical,
            )
            for poly in ordered_lines:
                points = poly.reshape(-1, 2)
                x1, y1, x2, y2 = _clamp_box(
                    int(points[:, 0].min()) - 4, int(points[:, 1].min()) - 4,
                    int(points[:, 0].max()) + 4, int(points[:, 1].max()) + 4, w, h,
                )
                if x2 - x1 >= 8 and y2 - y1 >= 8:
                    crops.append((index, Image.fromarray(rgb[y1:y2, x1:x2])))

        self._recognize_crops(crops, parts)
        fallback: list[tuple[int, Image.Image]] = []
        for index, block in enumerate(blocks):
            if not parts[index]:
                x1, y1, x2, y2 = _clamp_box(
                    block.xyxy[0] - 4, block.xyxy[1] - 4, block.xyxy[2] + 4, block.xyxy[3] + 4, w, h,
                )
                fallback.append((index, Image.fromarray(rgb[y1:y2, x1:x2])))
        self._recognize_crops(fallback, parts)
        for block, fragments in zip(blocks, parts):
            block.text = ("" if block.vertical else " ").join(fragments)
        return [block for block in blocks if _has_meaningful_text(block.text)]

    def _recognize_crops(self, crops: list[tuple[int, Image.Image]], parts: list[list[str]]) -> None:
        from manga_ocr.ocr import post_process

        keys = []
        unseen = {}
        for _, image in crops:
            grayscale = image.convert("L")
            key = (grayscale.size, hashlib.blake2b(grayscale.tobytes(), digest_size=16).digest())
            keys.append(key)
            if key in self._recognized:
                self._recognized.move_to_end(key)
            else:
                unseen.setdefault(key, grayscale)
        results = {key: self._recognized[key] for key in keys if key in self._recognized}
        new_items = list(unseen.items())
        batch_size = 8 if self.device == "cuda" else 4
        for start in range(0, len(new_items), batch_size):
            batch = new_items[start:start + batch_size]
            images = [image.convert("RGB") for _, image in batch]
            if len(images) == 1:
                texts = [self._mocr(images[0])]
            else:
                try:
                    inputs = self._mocr.processor(images, return_tensors="pt").pixel_values
                    tokens = self._mocr.model.generate(inputs.to(self._mocr.model.device), max_length=300)
                    texts = [
                        post_process(text)
                        for text in self._mocr.tokenizer.batch_decode(tokens.cpu(), skip_special_tokens=True)
                    ]
                except torch.OutOfMemoryError:
                    texts = [self._mocr(image) for image in images]
            for (key, _), text in zip(batch, texts):
                results[key] = text.strip()
                self._recognized[key] = results[key]
            while len(self._recognized) > 256:
                self._recognized.popitem(last=False)

        for (index, _), key in zip(crops, keys):
            if results[key]:
                parts[index].append(results[key])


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


def _extract_stroke_mask_and_colors(
    bgr_img: np.ndarray, poly: np.ndarray
) -> tuple[np.ndarray, tuple[int, int, int], tuple[int, int, int]]:
    """Estimate foreground/background colors and text-stroke mask inside a detected line polygon."""
    h, w = bgr_img.shape[:2]
    pts = np.round(poly).astype(np.int32).reshape(-1, 2)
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
    ch, cw = gray.shape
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
        fg_rgb = _sample_ink_color(crop, stroke_mask, (int(fg_bgr[2]), int(fg_bgr[1]), int(fg_bgr[0])))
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
        grp_sorted = [item for row in rows for item in sorted(row, key=lambda entry: entry[0][0])]
        bx1 = min(g[0][0] for g in grp_sorted)
        by1 = min(g[0][1] for g in grp_sorted)
        bx2 = max(g[0][2] for g in grp_sorted)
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
        self.reset_comic_timings()

    def reset_comic_timings(self) -> None:
        self.comic_timings = dict(ocr_gpu=0.0, ocr_cpu=0.0, ocr_gpu_blocks=0, ocr_cpu_blocks=0)

    def prepare_gpu(self) -> None:
        """Prepare the relevant DirectML sessions while retaining CPU fallback."""
        from onnxruntime import ExecutionMode, InferenceSession, SessionOptions, get_available_providers
        from app.local_hardware import _dedicated_memory

        if "DmlExecutionProvider" not in get_available_providers():
            return
        try:
            adapters = [
                (index, dedicated)
                for index, (name, dedicated) in enumerate(_dedicated_memory())
                if "basic render" not in name.lower()
            ]
            if not adapters:
                return
            device_id, _ = max(adapters, key=lambda adapter: adapter[1])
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
                gpu = InferenceSession(
                    cpu._model_path, sess_options=options,
                    providers=[("DmlExecutionProvider", {"device_id": device_id}), "CPUExecutionProvider"],
                )
                if gpu.get_providers()[0] != "DmlExecutionProvider":
                    return
                gpu.disable_fallback()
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
        except Exception:
            logging.getLogger(__name__).warning("DirectML OCR initialization failed", exc_info=True)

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
                self._general_sessions = []
            finally:
                for wrapper, cpu, _ in sessions:
                    wrapper.session = cpu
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


class LamaInpainter:
    """High-quality TorchScript LaMa inpainter running on GPU/CPU over masked ROIs."""

    def __init__(self, model_path: Path | None = None, device: str | None = None) -> None:
        self.model_path = model_path or (MODELS_DIR / "big-lama.pt")
        if not self.model_path.exists():
            raise FileNotFoundError(f"LaMa 인페인팅 모델을 찾을 수 없습니다: {self.model_path}")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # Windows native fopen can reject Unicode paths. Python opens the file first.
        with self.model_path.open("rb") as model_file:
            self.model = torch.jit.load(model_file, map_location=self.device)
        self.model.eval()

    @torch.inference_mode()
    def inpaint(
        self,
        bgr_img: np.ndarray,
        mask: np.ndarray,
        dilate_px: int = 7,
        roi_padding: int = 32,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Erase masked text regions using LaMa on cropped ROIs around connected mask components.
        Returns (inpainted_bgr, effective_binary_mask).
        """
        h, w = bgr_img.shape[:2]
        if mask is None or np.count_nonzero(mask) == 0:
            return bgr_img.copy(), np.zeros((h, w), dtype=np.uint8)

        bin_mask = ((mask > 30).astype(np.uint8)) * 255
        if dilate_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
            bin_mask = cv2.dilate(bin_mask, k, iterations=1)

        group_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (roi_padding * 2, roi_padding * 2))
        grouped = cv2.dilate(bin_mask, group_kernel, iterations=1)
        num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(grouped)

        result = bgr_img.copy()
        for label_idx in range(1, num_labels):
            x, y, rw, rh, _area = stats[label_idx]
            x1 = max(0, int(x) - roi_padding)
            y1 = max(0, int(y) - roi_padding)
            x2 = min(w, int(x + rw) + roi_padding)
            y2 = min(h, int(y + rh) + roi_padding)

            roi_bgr = result[y1:y2, x1:x2]
            roi_mask = bin_mask[y1:y2, x1:x2]
            if np.count_nonzero(roi_mask) == 0:
                continue

            roi_inpainted = self._run_lama_roi(roi_bgr, roi_mask)
            mask_bool = roi_mask > 0
            result[y1:y2, x1:x2][mask_bool] = roi_inpainted[mask_bool]

        return result, bin_mask

    def _run_lama_roi(self, roi_bgr: np.ndarray, roi_mask: np.ndarray) -> np.ndarray:
        rh, rw = roi_bgr.shape[:2]
        max_side = 1024
        scale = 1.0
        if max(rh, rw) > max_side:
            scale = max_side / float(max(rh, rw))
            work_bgr = cv2.resize(
                roi_bgr, (max(8, int(rw * scale)), max(8, int(rh * scale))), interpolation=cv2.INTER_AREA
            )
            work_mask = cv2.resize(
                roi_mask, (work_bgr.shape[1], work_bgr.shape[0]), interpolation=cv2.INTER_NEAREST
            )
        else:
            work_bgr = roi_bgr
            work_mask = roi_mask

        wh, ww = work_bgr.shape[:2]
        pad_h = (8 - wh % 8) % 8
        pad_w = (8 - ww % 8) % 8
        if pad_h or pad_w:
            work_bgr = cv2.copyMakeBorder(work_bgr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            work_mask = cv2.copyMakeBorder(work_mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)

        rgb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_t = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        mask_f = (work_mask > 127).astype(np.float32)
        mask_t = torch.from_numpy(mask_f).unsqueeze(0).unsqueeze(0).to(self.device)

        out = self.model(img_t, mask_t)
        out_np = out[0].detach().cpu().numpy().transpose(1, 2, 0)
        if out_np.max() <= 1.5:
            out_np = out_np * 255.0
        out_np = np.clip(out_np, 0, 255).astype(np.uint8)
        out_np = out_np[:wh, :ww]
        out_bgr = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)

        if scale != 1.0:
            out_bgr = cv2.resize(out_bgr, (rw, rh), interpolation=cv2.INTER_CUBIC)
        return out_bgr
