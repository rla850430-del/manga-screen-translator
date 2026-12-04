from __future__ import annotations

import time
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Callable, cast

import numpy as np
import torch

from app.config import AppConfig
from app.embedded_engine import translation_hardware_profile, use_vram_saver
from app.local_hardware import hardware_profile
from app.machine_translation import MachineTranslator
from app.ocr.acceleration import directml_device_id, supports_advanced_rapid
from app.ocr.comic_detector import ComicTextDetectorEngine
from app.ocr.common import DetectedBlock
from app.ocr.factory import OCRFactory
from app.ocr.filtering import FrameOCRFilter
from app.ocr.hayai import HayaiOCREngine
from app.ocr.interfaces import (
    BackgroundRestorer,
    ComicDetector,
    ComicRecognizer,
    OCRBackendFactory,
    ScreenRecognizer,
)
from app.ocr.manga import MangaOCREngine
from app.ocr.preferred_rapid import PreferredRapidOCR
from app.ocr.rapid import RapidOCREngine
from app.ocr.restoration import LamaInpainter
from app.renderer import (
    OverlayPatch,
    RenderedBlock,
    allocate_horizontal_bounds,
    build_overlay_patch,
    measure_source_layout,
    parse_text_color,
)
from app.translation_backends import (
    BackendFactory,
    create_translation_backend,
    update_translation_settings,
)


def compact_translation_batches(texts: list[str], max_chars: int = 400, max_blocks: int = 4):
    """Keep page batches small enough for the compact context, preserving order."""
    batch = []
    count = 0
    for text in texts:
        if batch and (len(batch) >= max_blocks or count + len(text) > max_chars):
            yield batch
            batch, count = [], 0
        batch.append(text)
        count += len(text)
    if batch:
        yield batch


@dataclass
class PipelineResult:
    patch: OverlayPatch | None
    blocks: list[RenderedBlock]
    timings_ms: dict[str, float]
    processing_ms: float = 0.0
    text_overlay: bool = False


class TranslationPipeline:
    """Coordinate OCR, translation, restoration and rendering for a captured frame.

    Inject either factory to replace an engine without changing the worker or
    rendering logic. Model initialization remains lazy via ensure_loaded().
    """

    def __init__(
        self, config: AppConfig, *,
        ocr_progress: Callable[[int], None] = lambda percent: None,
        ocr_factory: OCRBackendFactory | None = None,
        translation_factory: BackendFactory | None = None,
    ) -> None:
        self.config = config
        # Keep the existing module-level constructor names as injection points
        # for older callers/tests. New adapters can supply their own factory.
        self._ocr_factory = ocr_factory if ocr_factory is not None else OCRFactory(
            detector=ComicTextDetectorEngine, manga=MangaOCREngine,
            hayai=HayaiOCREngine, rapid=RapidOCREngine,
            preferred_rapid=PreferredRapidOCR, restorer=LamaInpainter,
            directml_device=directml_device_id, supports_advanced=supports_advanced_rapid,
        )
        self._closed = threading.Event()
        self._ocr_progress = ocr_progress
        cuda_available = torch.cuda.is_available()
        local_gpu = (translation_hardware_profile(hardware_profile).gpu
                     if config.embedded_local and not (config.google_translation or config.machine_translation)
                     and config.embedded_compute != "cpu" else None)
        self.low_vram = use_vram_saver(config.embedded_memory_mode, local_gpu)
        self.device = "cuda" if config.use_gpu and cuda_available and not self.low_vram else "cpu"
        self.ocr_device = "cuda" if config.ocr_compute != "cpu" and cuda_available and not self.low_vram else "cpu"
        self.detector: ComicDetector | None = None
        self.manga_ocr: ComicRecognizer | None = None
        self.rapid_ocrs: dict[tuple[str, bool, bool, bool, str], ComicRecognizer | ScreenRecognizer] = {}
        self.inpainter: BackgroundRestorer | None = None
        translator_factory = translation_factory if translation_factory is not None else create_translation_backend
        self.translator, self.embedded = translator_factory(config)

    def _is_comic_mode(self) -> bool:
        return "만화" in self.config.detection_mode

    def _vertical_output(self, block: DetectedBlock) -> bool:
        return not self.config.force_horizontal_translation and block.vertical and self.config.detection_mode != "만화/웹툰 (말풍선·가로쓰기)"

    def _use_manga_ocr(self) -> bool:
        return "일본어" in self.config.source_language and self._is_comic_mode()

    def _get_rapid_ocr(self, source_language: str) -> ComicRecognizer | ScreenRecognizer:
        """Compatibility alias for older test and integration callers."""
        return self._get_multilingual_ocr(source_language)

    def _get_multilingual_ocr(self, source_language: str) -> ComicRecognizer | ScreenRecognizer:
        comic = self._is_comic_mode()
        fast = self.config.fast_general_ocr and not comic
        gpu = self.config.ocr_compute != "cpu" and not self.low_vram
        profile = self.config.ocr_profile
        key = (source_language, fast, comic, gpu, profile)
        if key not in self.rapid_ocrs:
            self.rapid_ocrs[key] = self._ocr_factory.create_multilingual_recognizer(
                source_language, comic=comic, fast_detection=fast, profile=profile, prefer_gpu=gpu,
                progress=self._ocr_progress, cancelled=self._closed.is_set,
            )
        return self.rapid_ocrs[key]

    def ensure_loaded(self) -> None:
        if self._is_comic_mode() and self.detector is None:
            self.detector = self._ocr_factory.create_detector(self.ocr_device)
        if self._use_manga_ocr():
            if self.manga_ocr is None:
                self.manga_ocr = self._ocr_factory.create_japanese_recognizer(
                    self.config.ocr_profile, self.ocr_device,
                    self.config.ocr_compute != "cpu" and not self.low_vram,
                    progress=self._ocr_progress, cancelled=self._closed.is_set,
                )
        else:
            self._get_multilingual_ocr(self.config.source_language)
        if not self.config.fast_text_overlay and self.inpainter is None:
            self.inpainter = self._ocr_factory.create_restorer(self.device)

    def update_config(self, config: AppConfig) -> None:
        if (config.ocr_compute != self.config.ocr_compute
                or config.ocr_profile != self.config.ocr_profile):
            self.ocr_device = "cuda" if config.ocr_compute != "cpu" and torch.cuda.is_available() and not self.low_vram else "cpu"
            self.detector = None
            self.manga_ocr = None
            self.rapid_ocrs.clear()
        self.config = config
        update_translation_settings(config, self.translator, self.embedded)

    def close(self) -> None:
        self._closed.set()
        if close := getattr(self.translator, "close", None):
            close()
        if self.embedded is not None:
            self.embedded.close()

    def process_frame(
        self, bgr_img: np.ndarray, cancelled: Callable[[], bool] = lambda: False,
    ) -> PipelineResult | None:
        with ExitStack() as stack:
            return self._process_frame(bgr_img, cancelled, stack)

    def _process_frame(
        self, bgr_img: np.ndarray, cancelled: Callable[[], bool], stack: ExitStack,
    ) -> PipelineResult | None:
        started = time.perf_counter()
        if cancelled():
            return None
        self.ensure_loaded()
        if cancelled():
            return None
        translations: list[Future[tuple[list[str], float]]] = []
        pool: ThreadPoolExecutor | None = None

        def translate(blocks: list[DetectedBlock]) -> tuple[list[str], float]:
            if cancelled():
                return [], 0.0
            start = time.perf_counter()
            if self.low_vram:
                texts = []
                for batch in compact_translation_batches([block.text for block in blocks]):
                    if cancelled():
                        return [], 0.0
                    texts.extend(self.translator.translate_batch(batch))
            else:
                texts = self.translator.translate_batch([block.text for block in blocks])
            return texts, (time.perf_counter() - start) * 1000

        def collect_translations() -> tuple[list[str], float]:
            lines = []
            elapsed = 0.0
            for future in translations:
                if cancelled():
                    break
                texts, duration = future.result()
                lines.extend(texts)
                elapsed += duration
            return lines, elapsed
        timings: dict[str, float] = {}

        if self._is_comic_mode():
            assert self.detector is not None
            t0 = time.perf_counter()
            mask, blocks = self.detector.detect(
                bgr_img, source_language=self.config.source_language,
                refine_text_mask=not self.config.fast_text_overlay,
            )
            timings["detect"] = (time.perf_counter() - t0) * 1000.0
            if not blocks:
                return PipelineResult(
                    patch=None, blocks=[], timings_ms=timings,
                    processing_ms=(time.perf_counter() - started) * 1000,
                )

            if cancelled():
                return None
            t1 = time.perf_counter()
            block_filter = FrameOCRFilter(blocks)
            if self._use_manga_ocr():
                assert self.manga_ocr is not None
                ocr = self.manga_ocr
            else:
                ocr = cast(ComicRecognizer, self._get_multilingual_ocr(self.config.source_language))
            ocr.reset_comic_timings()

            if len(blocks) <= 8:
                blocks = block_filter.filter_recognized(ocr.recognize_blocks(bgr_img, blocks))
            else:
                pool = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="translation"))
                recognized = []
                for offset in range(0, len(blocks), 8):
                    if cancelled():
                        return None
                    batch = block_filter.filter_recognized(ocr.recognize_blocks(bgr_img, blocks[offset:offset + 8]))
                    if batch and not cancelled():
                        recognized.extend(batch)
                        translations.append(pool.submit(translate, batch))
                blocks = recognized
            timings["ocr"] = (time.perf_counter() - t1) * 1000.0
            timings.update(ocr.get_comic_timings())
        else:
            t0 = time.perf_counter()
            rapid = cast(ScreenRecognizer, self._get_multilingual_ocr(self.config.source_language))
            mask, blocks = rapid.detect_and_recognize_general(bgr_img)
            block_filter = FrameOCRFilter(blocks)
            blocks = block_filter.filter_recognized(blocks)
            timings["detect_ocr"] = (time.perf_counter() - t0) * 1000.0
            timings["ocr_directml"] = int(rapid.general_gpu_active)

        if not blocks:
            return PipelineResult(
                patch=None, blocks=[], timings_ms=timings,
                processing_ms=(time.perf_counter() - started) * 1000,
            )

        if cancelled():
            return None
        if self.config.fast_text_overlay:
            translated_list, timings["translate"] = (
                collect_translations() if translations else translate(blocks)
            )
            if cancelled():
                return None
            if isinstance(self.translator, MachineTranslator):
                timings["machine_cuda"] = int(self.translator.active_device == "CUDA")
            embedded = getattr(self.translator, "embedded", None)
            if embedded is not None and embedded.active_backend:
                timings["llm_rocm"] = int(embedded.active_backend.startswith("ROCm"))
                timings["llm_cpu"] = int(embedded.active_backend == "CPU")
            text_blocks = [
                RenderedBlock(blk.xyxy, blk.text, tr, self._vertical_output(blk), blk.fg_rgb, blk.bg_rgb,
                              preserve_source=isinstance(self.translator, MachineTranslator) and tr == blk.text,
                              widen_horizontal=self.config.force_horizontal_translation and blk.vertical,
                              vertical_rtl=self.config.vertical_rtl,
                              preserve_color=self.config.preserve_source_color,
                              custom_color=parse_text_color(self.config.custom_text_color))
                for blk, tr in block_filter.filter_translated(blocks, translated_list)
            ]
            allocate_horizontal_bounds(text_blocks, bgr_img.shape[1], bgr_img.shape[0],
                                       self.config.horizontal_expand_ratio, self.config.horizontal_expand_auto,
                                       self.config.horizontal_text_alignment)
            return PipelineResult(
                patch=None, blocks=text_blocks, timings_ms=timings, text_overlay=True,
                processing_ms=(time.perf_counter() - started) * 1000,
            )

        assert self.inpainter is not None
        if pool is None:
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="translation"))
            translations.append(pool.submit(translate, blocks))
        t3 = time.perf_counter()
        h, w = bgr_img.shape[:2]
        block_roi_mask = np.zeros((h, w), dtype=np.uint8)
        for blk in blocks:
            x1, y1, x2, y2 = blk.xyxy
            block_roi_mask[max(0, y1 - 10):min(h, y2 + 10), max(0, x1 - 10):min(w, x2 + 10)] = 255
        filtered_mask = np.bitwise_and(mask, block_roi_mask)

        if cancelled():
            return None
        inpainted_bgr, eff_mask = self.inpainter.inpaint(
            bgr_img,
            filtered_mask,
            dilate_px=self.config.mask_dilate,
            roi_padding=self.config.inpaint_padding,
        )
        timings["inpaint"] = (time.perf_counter() - t3) * 1000.0
        translated_list, timings["translate"] = collect_translations()

        if cancelled():
            return None
        t4 = time.perf_counter()
        rendered_blocks = [
            RenderedBlock(
                xyxy=blk.xyxy,
                source_text=blk.text,
                translated_text=tr,
                vertical=self._vertical_output(blk),
                fg_rgb=blk.fg_rgb,
                bg_rgb=blk.bg_rgb,
                preserve_source=isinstance(self.translator, MachineTranslator) and tr == blk.text,
                widen_horizontal=self.config.force_horizontal_translation and blk.vertical,
                vertical_rtl=self.config.vertical_rtl,
                preserve_color=self.config.preserve_source_color,
                custom_color=parse_text_color(self.config.custom_text_color),
                source_layout=measure_source_layout(
                    filtered_mask, blk.xyxy, blk.lines, blk.vertical,
                    prefer_left=not self._is_comic_mode(),
                ),
            )
            for blk, tr in block_filter.filter_translated(blocks, translated_list)
        ]

        allocate_horizontal_bounds(rendered_blocks, w, h,
                                   self.config.horizontal_expand_ratio, self.config.horizontal_expand_auto,
                                   self.config.horizontal_text_alignment)
        patch = build_overlay_patch(
            inpainted_bgr=inpainted_bgr,
            text_mask=eff_mask,
            blocks=rendered_blocks,
            font_path=self.config.font_path,
            min_font_size=self.config.min_font_size,
            max_font_size=self.config.max_font_size,
            target_language=self.config.target_language,
            auto_font_size=self.config.auto_font_size,
            allow_overflow=self.config.allow_font_overflow,
            overlay_font_path=self.config.overlay_font_path,
        )
        timings["render"] = (time.perf_counter() - t4) * 1000.0
        if isinstance(self.translator, MachineTranslator):
            timings["machine_cuda"] = int(self.translator.active_device == "CUDA")
        embedded = getattr(self.translator, "embedded", None)
        if embedded is not None and embedded.active_backend:
            timings["llm_rocm"] = int(embedded.active_backend.startswith("ROCm"))
            timings["llm_cpu"] = int(embedded.active_backend == "CPU")

        return PipelineResult(
            patch=patch, blocks=rendered_blocks, timings_ms=timings,
            processing_ms=(time.perf_counter() - started) * 1000,
        )
