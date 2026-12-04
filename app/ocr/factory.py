"""Default OCR selection policy and replaceable adapter constructors."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .acceleration import directml_device_id, supports_advanced_rapid
from .comic_detector import ComicTextDetectorEngine
from .hayai import HayaiOCREngine
from .interfaces import (
    BackgroundRestorer,
    CancelCallback,
    ComicDetector,
    ComicRecognizer,
    HybridRecognizer,
    ProgressCallback,
    ScreenRecognizer,
)
from .manga import MangaOCREngine
from .preferred_rapid import PreferredRapidOCR
from .rapid import RapidOCREngine
from .restoration import LamaInpainter


@dataclass
class OCRFactory:
    """Create only the engines needed by the current settings.

    Constructors are injectable for alternative OCR libraries and tests.
    The default routing retains the original MangaOCR/Hayai/RapidOCR,
    CUDA/DirectML/CPU and profile fallback choices.
    """

    detector: Callable[..., ComicDetector] = ComicTextDetectorEngine
    manga: Callable[..., ComicRecognizer] = MangaOCREngine
    hayai: Callable[..., ComicRecognizer] = HayaiOCREngine
    rapid: Callable[..., HybridRecognizer] = RapidOCREngine
    preferred_rapid: Callable[..., ScreenRecognizer] = PreferredRapidOCR
    restorer: Callable[..., BackgroundRestorer] = LamaInpainter
    directml_device: Callable[[], int | None] = directml_device_id
    supports_advanced: Callable[[str], bool] = supports_advanced_rapid

    def create_detector(self, device: str) -> ComicDetector:
        try:
            return self.detector(device=device)
        except RuntimeError:
            if device != "cuda":
                raise
            return self.detector(device="cpu")

    def create_japanese_recognizer(
        self, profile: str, device: str, prefer_gpu: bool, *,
        progress: ProgressCallback, cancelled: CancelCallback,
    ) -> ComicRecognizer:
        hayai_backend = None
        if profile == "new" and prefer_gpu:
            if device == "cuda":
                hayai_backend = "cuda"
            elif self.directml_device() is not None:
                hayai_backend = "directml"
        if hayai_backend:
            return self.hayai(backend=hayai_backend, progress=progress, cancelled=cancelled)

        try:
            return self.manga(device=device)
        except RuntimeError:
            if device != "cuda":
                raise
            return self.manga(device="cpu")

    def create_multilingual_recognizer(
        self, source_language: str, *, comic: bool, fast_detection: bool,
        profile: str, prefer_gpu: bool, progress: ProgressCallback, cancelled: CancelCallback,
    ) -> ComicRecognizer | ScreenRecognizer:
        if profile == "new" and prefer_gpu and not comic and self.supports_advanced(source_language):
            return self.preferred_rapid(
                source_language, fast_detection, progress=progress, cancelled=cancelled,
            )

        engine = self.rapid(source_language=source_language, fast_detection=fast_detection, comic_crops=comic)
        if prefer_gpu:
            engine.prepare_gpu()
        return engine

    def create_restorer(self, device: str) -> BackgroundRestorer:
        try:
            return self.restorer(device=device)
        except RuntimeError:
            if device != "cuda":
                raise
            return self.restorer(device="cpu")
