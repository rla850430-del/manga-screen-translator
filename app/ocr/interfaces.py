"""Interfaces consumed by the translation pipeline.

Images are OpenCV BGR uint8 arrays; masks are uint8 arrays with one byte
per pixel. Bounding boxes use (left, top, right, bottom) in image pixels.
Adapters may implement these protocols structurally, without inheritance.
A recognition adapter must preserve input block order when removing
blocks that contain no meaningful text.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol

import numpy as np

from .common import DetectedBlock


ProgressCallback = Callable[[int], None]
CancelCallback = Callable[[], bool]


class ComicDetector(Protocol):
    """Find speech/text blocks and produce their original-text mask."""

    def detect(
        self, bgr_img: np.ndarray, source_language: str, *, refine_text_mask: bool = True,
    ) -> tuple[np.ndarray, list[DetectedBlock]]: ...


class ComicRecognizer(Protocol):
    """Recognize pre-detected blocks, preserving their geometry and reading order."""

    def recognize_blocks(
        self, bgr_img: np.ndarray, blocks: list[DetectedBlock],
    ) -> list[DetectedBlock]: ...

    def reset_comic_timings(self) -> None:
        """Reset an optional device-specific measurement for the current frame."""

    def get_comic_timings(self) -> Mapping[str, float]:
        """Return optional existing UI telemetry keys; empty mappings are valid."""
        return {}


class ScreenRecognizer(Protocol):
    """Combined detector and recognizer for ordinary screen content."""

    @property
    def general_gpu_active(self) -> bool: ...

    def detect_and_recognize_general(
        self, bgr_img: np.ndarray,
    ) -> tuple[np.ndarray, list[DetectedBlock]]: ...


class HybridRecognizer(ComicRecognizer, ScreenRecognizer, Protocol):
    """Adapter supporting both pre-detected blocks and complete screens."""

    def prepare_gpu(self) -> None: ...


class BackgroundRestorer(Protocol):
    """Remove masked original text and return the restored image and effective mask."""

    def inpaint(
        self, bgr_img: np.ndarray, mask: np.ndarray, dilate_px: int = 7, roi_padding: int = 32,
    ) -> tuple[np.ndarray, np.ndarray]: ...


class OCRBackendFactory(Protocol):
    """Construct adapters independently of the UI, worker and pipeline."""

    def create_detector(self, device: str) -> ComicDetector: ...

    def create_japanese_recognizer(
        self, profile: str, device: str, prefer_gpu: bool, *,
        progress: ProgressCallback, cancelled: CancelCallback,
    ) -> ComicRecognizer: ...

    def create_multilingual_recognizer(
        self, source_language: str, *, comic: bool, fast_detection: bool,
        profile: str, prefer_gpu: bool, progress: ProgressCallback, cancelled: CancelCallback,
    ) -> ComicRecognizer | ScreenRecognizer:
        """Return a ComicRecognizer for comic=True, a ScreenRecognizer otherwise."""
        ...

    def create_restorer(self, device: str) -> BackgroundRestorer: ...
