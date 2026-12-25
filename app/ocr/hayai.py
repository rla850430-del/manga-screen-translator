"""Hayai whole-block Japanese OCR with safe legacy fallback."""
from __future__ import annotations

import hashlib
import logging
import os
from collections import OrderedDict

import cv2
import torch
from PIL import Image

from app.ocr_assets import OCRPreparationCancelled, ensure_ocr_assets, ensure_hayai_directml_assets
from .acceleration import directml_device_id, is_rocm_device
from .common import _clamp_box, _has_meaningful_text
from .manga import MangaOCREngine

LOG = logging.getLogger(__name__)


class HayaiOCREngine:
    """Japanese manga whole-block recognition on CUDA or DirectML, with legacy fallback."""

    def __init__(self, *, backend="cuda", progress=lambda percent: None, cancelled=lambda: False):
        self._model = self._processor = self._fallback = None
        self._cache = OrderedDict()
        self._cancelled = cancelled
        self._backend = backend
        self.directml_lost = False
        try:
            if backend == "directml":
                from app.hayai_vendor.inference_onnx import HayaiONNXPipeline
                device_id = directml_device_id()
                if device_id is None:
                    raise RuntimeError("DirectML GPU unavailable")
                folder = ensure_hayai_directml_assets(progress, cancelled)
                self.directml_lost = True
                self._model = HayaiONNXPipeline(
                    folder, precision="fp32",
                    providers=[("DmlExecutionProvider", {"device_id": device_id}), "CPUExecutionProvider"],
                    num_threads=4,
                )
                if not all(session.get_providers()[0] == "DmlExecutionProvider"
                           for session in (self._model.prefill_sess, self._model.decode_sess)):
                    raise RuntimeError("Hayai DirectML provider failed to load")
                self.directml_lost = False
                LOG.info("Hayai DirectML comic OCR enabled")
                return
            folder = ensure_ocr_assets("hayai-supernova", progress, cancelled)
            os.environ.setdefault("HAYAI_DISABLE_COMPILE", "1")
            from app.hayai_vendor.configuration_hayai import HayaiConfig
            from app.hayai_vendor.modeling_hayai import HayaiModel
            from app.hayai_vendor.processing_hayai import HayaiImageProcessor, HayaiProcessor
            from transformers import AutoTokenizer

            configuration = HayaiConfig.from_pretrained(str(folder), local_files_only=True)
            # Official SigLIP2 NaFlex uses the default visual configuration.
            # Embed that configuration rather than doing a network lookup during inference.
            configuration.vision_config = {"model_type": "siglip2_vision_model"}
            self._model = HayaiModel.from_pretrained(
                str(folder), config=configuration, local_files_only=True, use_safetensors=True,
            ).cuda().eval()
            self._processor = HayaiProcessor(
                image_processor=HayaiImageProcessor.from_pretrained(str(folder), local_files_only=True),
                tokenizer=AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False),
            )
            LOG.info("New Japanese comic OCR enabled")
        except OCRPreparationCancelled:
            raise
        except Exception:
            LOG.exception("New Japanese OCR unavailable; using original OCR")
            self._model = self._processor = None
        if self._model is None:
            self._activate_fallback()

    @property
    def directml_active(self):
        return self._backend == "directml" and self.using_hayai

    def _activate_fallback(self):
        if self._cancelled():
            raise OCRPreparationCancelled()
        if self._fallback is None:
            if self._backend == "cuda":
                try:
                    self._fallback = MangaOCREngine("cuda")
                except RuntimeError:
                    self._fallback = MangaOCREngine("cpu")
            else:
                self._fallback = MangaOCREngine("cpu")
        return self._fallback

    @property
    def using_hayai(self) -> bool:
        return self._model is not None

    @property
    def device(self):
        return self._backend if self.using_hayai else self._activate_fallback().device

    def reset_comic_timings(self) -> None:
        """No separate per-device timing breakdown for this recognizer."""

    def get_comic_timings(self) -> dict[str, float]:
        return {
            "ocr_manga_cuda": int(self.device == "cuda"),
            "ocr_manga_rocm": int(is_rocm_device(self.device)),
            "ocr_hayai_directml": int(self.device == "directml"),
            "ocr_hayai": int(self.using_hayai),
        }

    def recognize_blocks(self, bgr_img, blocks):
        if self._model is None:
            return self._activate_fallback().recognize_blocks(bgr_img, blocks)
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        keys, pending = [], OrderedDict()
        for block in blocks:
            x1, y1, x2, y2 = _clamp_box(
                block.xyxy[0] - 4, block.xyxy[1] - 4,
                block.xyxy[2] + 4, block.xyxy[3] + 4, w, h,
            )
            crop = Image.fromarray(rgb[y1:y2, x1:x2])
            key = (crop.size, hashlib.blake2b(crop.tobytes(), digest_size=16).digest())
            keys.append(key)
            if key in self._cache:
                self._cache.move_to_end(key)
            else:
                pending.setdefault(key, crop)
        try:
            items = list(pending.items())
            with torch.inference_mode():
                for start in range(0, len(items), 8):
                    batch = items[start:start + 8]
                    images = [image for _, image in batch]
                    if self._backend == "directml":
                        outputs = self._model.ocr(images, max_patches=256, batch_size=8, max_new_tokens=128)
                    else:
                        outputs = self._model.ocr(
                            images, self._processor, max_patches=256,
                            batch_size=8, max_new_tokens=128, escalate=False, use_cuda_graph=False,
                        )
                    if len(outputs) != len(batch):
                        raise RuntimeError("Incorrect OCR output count")
                    for (key, _), output in zip(batch, outputs):
                        self._cache[key] = str(output).strip()
            fallback = []
            for block, key in zip(blocks, keys):
                block.text = self._cache[key]
                if not _has_meaningful_text(block.text):
                    fallback.append(block)
            if fallback:
                self._activate_fallback().recognize_blocks(bgr_img, fallback)
                for block, key in zip(blocks, keys):
                    if _has_meaningful_text(block.text):
                        self._cache[key] = block.text
            while len(self._cache) > 256:
                self._cache.popitem(last=False)
            return [block for block in blocks if _has_meaningful_text(block.text)]
        except OCRPreparationCancelled:
            raise
        except Exception:
            LOG.exception("New Japanese OCR failed; using original OCR")
            self._model = self._processor = None
            self.directml_lost = self._backend == "directml"
            self._cache.clear()
        # Leave the exception scope before creating another GPU model.
        if self._backend == "cuda":
            torch.cuda.empty_cache()
        return self._activate_fallback().recognize_blocks(bgr_img, blocks)
