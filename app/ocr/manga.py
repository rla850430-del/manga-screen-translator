"""Legacy Japanese recognition adapter (Manga OCR)."""
from __future__ import annotations

import hashlib
import logging
from collections import OrderedDict

import cv2
import numpy as np
import torch
from PIL import Image

from .acceleration import is_rocm_device
from .common import DetectedBlock, _clamp_box, _has_meaningful_text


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

    def reset_comic_timings(self) -> None:
        """No separate per-device timing breakdown for this recognizer."""

    def get_comic_timings(self) -> dict[str, float]:
        return {
            "ocr_manga_cuda": int(self.device == "cuda"),
            "ocr_manga_rocm": int(is_rocm_device(self.device)),
            "ocr_hayai_directml": int(self.device == "directml"),
            "ocr_hayai": 0,
        }

    def recognize_blocks(self, bgr_img: np.ndarray, blocks: list[DetectedBlock]) -> list[DetectedBlock]:
        try:
            return self._recognize_blocks(bgr_img, blocks)
        except RuntimeError:
            if not is_rocm_device(self.device):
                raise
            logging.getLogger(__name__).exception("ROCm Manga OCR failed; switching to CPU")
            self.__init__("cpu")
            return self._recognize_blocks(bgr_img, blocks)

    def _recognize_blocks(self, bgr_img, blocks):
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
