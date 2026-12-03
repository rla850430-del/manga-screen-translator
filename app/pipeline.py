from __future__ import annotations

import time
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from app.config import AppConfig
from app.embedded_engine import EmbeddedEngine, VULKAN_BINARY, use_vram_saver
from app.local_hardware import hardware_profile
from app.google_translation import GoogleTranslator
from app.machine_translation import MachineTranslator
from app.ollama_connection import load_google_key, load_ollama_key
from app.ocr_upgrade import HayaiOCREngine, PreferredRapidOCR, directml_device_id, supports_advanced_rapid
from app.renderer import OverlayPatch, RenderedBlock, build_overlay_patch, measure_source_layout, allocate_horizontal_bounds, parse_text_color
from app.translator import GemmaTranslator
from app.vision import (
    ComicTextDetectorEngine,
    DetectedBlock,
    LamaInpainter,
    MangaOCREngine,
    RapidOCREngine,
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
    """End-to-end Multilingual Screen/Manga -> Detect -> OCR -> Gemma -> LaMa -> Overlay Patch."""

    def __init__(self, config: AppConfig, *, ocr_progress: Callable[[int], None] = lambda percent: None) -> None:
        self.config = config
        self._closed = threading.Event()
        self._ocr_progress = ocr_progress
        cuda_available = torch.cuda.is_available()
        local_gpu = (hardware_profile(VULKAN_BINARY).gpu
                     if config.embedded_local and not (config.google_translation or config.machine_translation)
                     and config.embedded_compute != "cpu" else None)
        self.low_vram = use_vram_saver(config.embedded_memory_mode, local_gpu)
        self.device = "cuda" if config.use_gpu and cuda_available and not self.low_vram else "cpu"
        self.ocr_device = "cuda" if config.ocr_compute != "cpu" and cuda_available and not self.low_vram else "cpu"
        self.detector: ComicTextDetectorEngine | None = None
        self.manga_ocr: MangaOCREngine | HayaiOCREngine | None = None
        self.rapid_ocrs: dict[tuple[str, bool, bool, bool, str], RapidOCREngine | PreferredRapidOCR] = {}
        self.inpainter: LamaInpainter | None = None
        self.embedded = None
        if config.embedded_local and not (config.google_translation or config.machine_translation):
            self.embedded = EmbeddedEngine(config.embedded_model, config.embedded_compute, config.embedded_memory_mode)
        if config.machine_translation:
            self.translator = MachineTranslator(config.source_language, config.target_language, config.machine_compute)
        elif config.google_translation:
            self.translator = GoogleTranslator(load_google_key(), config.google_monthly_limit, config.target_language)
        else:
            self.translator = GemmaTranslator(
                embedded=self.embedded,
                ollama_url=config.ollama_url,
                api_key="" if self.embedded else load_ollama_key(config.ollama_url),
                model_name=config.model_name,
                source_language=config.source_language,
                target_language=config.target_language,
            )

    def _is_comic_mode(self) -> bool:
        return "만화" in self.config.detection_mode

    def _vertical_output(self, block: DetectedBlock) -> bool:
        return not self.config.force_horizontal_translation and block.vertical and self.config.detection_mode != "만화/웹툰 (말풍선·가로쓰기)"

    def _use_manga_ocr(self) -> bool:
        return "일본어" in self.config.source_language and self._is_comic_mode()

    def _get_rapid_ocr(self, source_language: str) -> RapidOCREngine | PreferredRapidOCR:
        comic = self._is_comic_mode()
        fast = self.config.fast_general_ocr and not comic
        gpu = self.config.ocr_compute != "cpu" and not self.low_vram
        profile = self.config.ocr_profile
        key = (source_language, fast, comic, gpu, profile)
        if key not in self.rapid_ocrs:
            if profile == "new" and gpu and not comic and supports_advanced_rapid(source_language):
                self.rapid_ocrs[key] = PreferredRapidOCR(
                    source_language, fast, progress=self._ocr_progress, cancelled=self._closed.is_set,
                )
            else:
                self.rapid_ocrs[key] = RapidOCREngine(
                    source_language=source_language, fast_detection=fast, comic_crops=comic,
                )
                if gpu:
                    self.rapid_ocrs[key].prepare_gpu()
        return self.rapid_ocrs[key]

    def ensure_loaded(self) -> None:
        if self._is_comic_mode() and self.detector is None:
            try:
                self.detector = ComicTextDetectorEngine(device=self.ocr_device)
            except RuntimeError:
                if self.ocr_device != "cuda":
                    raise
                self.detector = ComicTextDetectorEngine(device="cpu")
        if self._use_manga_ocr():
            if self.manga_ocr is None:
                hayai_backend = None
                if self.config.ocr_profile == "new" and self.config.ocr_compute != "cpu" and not self.low_vram:
                    if self.ocr_device == "cuda":
                        hayai_backend = "cuda"
                    elif directml_device_id() is not None:
                        hayai_backend = "directml"
                if hayai_backend:
                    self.manga_ocr = HayaiOCREngine(
                        backend=hayai_backend, progress=self._ocr_progress, cancelled=self._closed.is_set,
                    )
                else:
                    try:
                        self.manga_ocr = MangaOCREngine(device=self.ocr_device)
                    except RuntimeError:
                        if self.ocr_device != "cuda":
                            raise
                        self.manga_ocr = MangaOCREngine(device="cpu")
        else:
            self._get_rapid_ocr(self.config.source_language)
        if not self.config.fast_text_overlay and self.inpainter is None:
            self.inpainter = LamaInpainter(device=self.device)

    def update_config(self, config: AppConfig) -> None:
        if (config.ocr_compute != self.config.ocr_compute
                or config.ocr_profile != self.config.ocr_profile):
            self.ocr_device = "cuda" if config.ocr_compute != "cpu" and torch.cuda.is_available() and not self.low_vram else "cpu"
            self.detector = None
            self.manga_ocr = None
            self.rapid_ocrs.clear()
        self.config = config
        self.translator.update_settings(
            ollama_url=config.ollama_url,
            api_key="" if self.embedded or config.google_translation or config.machine_translation else load_ollama_key(config.ollama_url),
            model_name=config.model_name,
            source_language=config.source_language,
            target_language=config.target_language,
        )

    def close(self) -> None:
        self._closed.set()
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
            if self._use_manga_ocr():
                assert self.manga_ocr is not None
                ocr = self.manga_ocr
            else:
                ocr = self._get_rapid_ocr(self.config.source_language)
                ocr.reset_comic_timings()

            if len(blocks) <= 8:
                blocks = ocr.recognize_blocks(bgr_img, blocks)
            else:
                pool = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="translation"))
                recognized = []
                for offset in range(0, len(blocks), 8):
                    if cancelled():
                        return None
                    batch = ocr.recognize_blocks(bgr_img, blocks[offset:offset + 8])
                    if batch and not cancelled():
                        recognized.extend(batch)
                        translations.append(pool.submit(translate, batch))
                blocks = recognized
            timings["ocr"] = (time.perf_counter() - t1) * 1000.0
            if isinstance(ocr, (MangaOCREngine, HayaiOCREngine)):
                timings["ocr_manga_cuda"] = int(ocr.device == "cuda")
                timings["ocr_hayai_directml"] = int(ocr.device == "directml")
                timings["ocr_hayai"] = int(isinstance(ocr, HayaiOCREngine) and ocr.using_hayai)
            elif isinstance(ocr, RapidOCREngine):
                timings.update(ocr.comic_timings)
        else:
            t0 = time.perf_counter()
            rapid = self._get_rapid_ocr(self.config.source_language)
            mask, blocks = rapid.detect_and_recognize_general(bgr_img)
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
            text_blocks = [
                RenderedBlock(blk.xyxy, blk.text, tr, self._vertical_output(blk), blk.fg_rgb, blk.bg_rgb,
                              preserve_source=isinstance(self.translator, MachineTranslator) and tr == blk.text,
                              widen_horizontal=self.config.force_horizontal_translation and blk.vertical,
                              preserve_color=self.config.preserve_source_color,
                              custom_color=parse_text_color(self.config.custom_text_color))
                for blk, tr in zip(blocks, translated_list)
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
                preserve_color=self.config.preserve_source_color,
                custom_color=parse_text_color(self.config.custom_text_color),
                source_layout=measure_source_layout(
                    filtered_mask, blk.xyxy, blk.lines, blk.vertical,
                    prefer_left=not self._is_comic_mode(),
                ),
            )
            for blk, tr in zip(blocks, translated_list)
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

        return PipelineResult(
            patch=patch, blocks=rendered_blocks, timings_ms=timings,
            processing_ms=(time.perf_counter() - started) * 1000,
        )
