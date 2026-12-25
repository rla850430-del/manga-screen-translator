"""Preferred PP-OCRv6 Medium adapter with Small fallback."""
from __future__ import annotations

import logging

from app.ocr_assets import OCRPreparationCancelled, ensure_ocr_assets
from .rapid import RapidOCREngine

LOG = logging.getLogger(__name__)


class PreferredRapidOCR:
    """Prefer PP-OCRv6 Medium for compatible general GPU OCR."""

    def __init__(self, source_language, fast_detection, *, progress=lambda percent: None, cancelled=lambda: False):
        self._source_language = source_language
        self._fast_detection = fast_detection
        self._medium = True
        self._engine = None
        self._lost_medium = False
        self._last_gpu_active = None
        self._cancelled = cancelled
        try:
            folder = ensure_ocr_assets("pp-v6-medium", progress, cancelled)
            self._engine = RapidOCREngine(
                source_language, fast_detection=fast_detection,
                medium_models=(folder / "PP-OCRv6_det_medium.onnx", folder / "PP-OCRv6_rec_medium.onnx"),
            )
            self._engine.prepare_gpu()
            if self._engine.general_gpu_active:
                LOG.info("New general OCR enabled")
                return
        except OCRPreparationCancelled:
            raise
        except Exception:
            LOG.exception("New general OCR unavailable; using original OCR")
        self._use_small()

    def _use_small(self):
        if self._cancelled():
            raise OCRPreparationCancelled()
        if self._engine is not None:
            self._lost_medium = self._engine.directml_lost or self._engine.general_gpu_active
        self._medium = False
        self._engine = RapidOCREngine(self._source_language, fast_detection=self._fast_detection)
        self._engine.prepare_gpu()

    @property
    def directml_active(self):
        return self._engine.general_gpu_active

    @property
    def directml_lost(self):
        return self._lost_medium or self._engine.directml_lost

    @directml_lost.setter
    def directml_lost(self, value):
        self._lost_medium = self._engine.directml_lost = value

    @property
    def general_gpu_active(self):
        if self._last_gpu_active is not None:
            return self._last_gpu_active
        return self._engine.general_gpu_active

    def detect_and_recognize_general(self, image):
        try:
            result = self._engine.detect_and_recognize_general(image)
            self._last_gpu_active = self._engine.general_gpu_active
            if self._medium and not self._last_gpu_active:
                self._use_small()
            return result
        except OCRPreparationCancelled:
            raise
        except Exception:
            if not self._medium:
                raise
            LOG.exception("New general OCR failed; using original OCR")
        self._use_small()
        result = self._engine.detect_and_recognize_general(image)
        self._last_gpu_active = self._engine.general_gpu_active
        return result
