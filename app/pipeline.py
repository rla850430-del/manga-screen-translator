from __future__ import annotations

import gc
import re
import time
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Callable, cast
from urllib.parse import urlsplit

import numpy as np
import torch

from app.config import AppConfig
from app.embedded_engine import translation_gpu_candidates, translation_hardware_profile, use_vram_saver
from app.languages import AUTO_DETECTION_MODE, DETECTION_MODES
from app.local_hardware import hardware_profile
from app.machine_translation import MachineTranslator
from app.ollama_connection import ollama_base_url
from app.ocr.acceleration import directml_device_id, supports_advanced_rapid
from app.ocr.comic_detector import ComicTextDetectorEngine
from app.ocr.common import DetectedBlock
from app.ocr.factory import OCRFactory
from app.ocr.filtering import FrameOCRFilter, suppress_document_furigana
from app.ocr.hayai import HayaiOCREngine
from app.ocr.interfaces import (
    BackgroundRestorer,
    ComicDetector,
    ComicRecognizer,
    OCRBackendFactory,
    ScreenRecognizer,
)
from app.ocr.manga import MangaOCREngine
from app.ocr.mode_selector import ModeChoice, choose_document_mode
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
from app.translation.batching import compact_translation_batches
from app.translation.llm import GemmaTranslator
from app.translation.ollama import OLLAMA_NUM_CTX
from app.translation_backends import (
    BackendFactory,
    create_translation_backend,
    selected_backend,
    update_translation_settings,
)

# Comic recognition is streamed in batches of this size so translation of
# the first speech bubbles can start while the rest are still being read.
COMIC_OCR_BATCH = 8
# Extra pixels around each recognized block that LaMa may restore.
RESTORE_BLOCK_MARGIN = 10
COMIC_VERTICAL_MODE = DETECTION_MODES[0]
COMIC_HORIZONTAL_MODE = DETECTION_MODES[1]
DOCUMENT_MODE = DETECTION_MODES[2]

Cancelled = Callable[[], bool]
TranslationJob = Future[tuple[list[str], float]]


def preparation_settings(config: AppConfig) -> tuple:
    """Configuration that can change the preparation key, without probing devices."""
    backend = selected_backend(config)
    model_settings = (
        (config.embedded_model, config.embedded_compute) if backend == "embedded"
        else (ollama_base_url(config.ollama_url), config.model_name)
    )
    return (backend, model_settings, config.embedded_memory_mode, config.use_gpu,
            config.ocr_compute, config.ocr_profile, config.detection_mode,
            config.fast_text_overlay, "일본어" in config.source_language)


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def _normalize_ellipsis(text: str) -> str:
    text = re.sub(r"[·・･]{3,}", "…", text)

    def replace(match: re.Match[str]) -> str:
        run = match.group()
        return "..." if len(run) >= 3 or any(mark in run for mark in "…⋯‥") else run

    return re.sub(r"[.．…⋯‥]+", replace, text)


@dataclass
class PipelineResult:
    patch: OverlayPatch | None
    blocks: list[RenderedBlock]
    timings_ms: dict[str, float]
    processing_ms: float = 0.0
    text_overlay: bool = False
    selected_mode: str = ""
    mode_choice: ModeChoice | None = None


class _FrameJob:
    """Per-frame state: timings, effective mode, and background translations."""

    def __init__(
        self, stack: ExitStack, cancelled: Cancelled, *,
        detection_mode: str = "", comic_mode: bool = True,
        mode_choice: ModeChoice | None = None,
    ) -> None:
        self.started = time.perf_counter()
        self.cancelled = cancelled
        self.detection_mode = detection_mode
        self.comic_mode = comic_mode
        self.mode_choice = mode_choice
        self.timings: dict[str, float] = {}
        self.translations: list[TranslationJob] = []
        self._stack = stack
        self._pool: ThreadPoolExecutor | None = None

    def submit_translation(self, translate: Callable[[list[DetectedBlock]], tuple[list[str], float]],
                           blocks: list[DetectedBlock]) -> None:
        if self._pool is None:
            self._pool = self._stack.enter_context(
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="translation"))
        self.translations.append(self._pool.submit(translate, blocks))

    def collect_translations(self) -> tuple[list[str], float]:
        lines: list[str] = []
        elapsed = 0.0
        for future in self.translations:
            if self.cancelled():
                break
            texts, duration = future.result()
            lines.extend(texts)
            elapsed += duration
        return lines, elapsed

    def result(self, patch: OverlayPatch | None = None, blocks: list[RenderedBlock] | None = None, *,
               text_overlay: bool = False) -> PipelineResult:
        return PipelineResult(
            patch=patch, blocks=blocks or [], timings_ms=self.timings, text_overlay=text_overlay,
            processing_ms=_elapsed_ms(self.started),
            selected_mode=self.detection_mode,
            mode_choice=self.mode_choice,
        )


class TranslationPipeline:
    """Coordinate OCR, translation, restoration and rendering for a captured frame.

    Inject either factory to replace an engine without changing the worker or
    rendering logic. Model initialization remains lazy via ensure_loaded().

    Frame flow (process_frame):
      1. recognize: comic detector + block OCR, or whole-screen OCR
      2. translate: in a background thread while restoration runs
      3. compose: text-only overlay (fast mode), or LaMa restoration + rendered patch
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
        local_gpu = (translation_hardware_profile(hardware_profile).gpu
                     if config.embedded_local and not (config.google_translation or config.machine_translation)
                     and config.embedded_compute != "cpu" else None)
        self.low_vram = use_vram_saver(config.embedded_memory_mode, local_gpu)
        cuda_available = torch.cuda.is_available()
        self.device = "cuda" if config.use_gpu and cuda_available and not self.low_vram else "cpu"
        self.ocr_device = self._ocr_device_for(config, cuda_available)
        self.detector: ComicDetector | None = None
        self.manga_ocr: ComicRecognizer | None = None
        self._ocr_creation_failed = False
        self.rapid_ocrs: dict[tuple[str, bool, bool, bool, str], ComicRecognizer | ScreenRecognizer] = {}
        self.inpainter: BackgroundRestorer | None = None
        translator_factory = translation_factory if translation_factory is not None else create_translation_backend
        self._translator_factory = translator_factory
        self.translator, self.embedded = translator_factory(config)
        self._embedded_gpu_available: bool | None = None

    # ------------------------------------------------------------------ settings

    def _ocr_device_for(self, config: AppConfig, cuda_available: bool | None = None) -> str:
        if cuda_available is None:
            cuda_available = torch.cuda.is_available()
        return "cuda" if config.ocr_compute != "cpu" and cuda_available and not self.low_vram else "cpu"

    def _ocr_prefers_gpu(self) -> bool:
        return self.config.ocr_compute != "cpu" and not self.low_vram

    def _uses_gpu_for_frames(self) -> bool:
        config = self.config
        if not config.fast_text_overlay and self.device == "cuda":
            return True
        comic = self._is_comic_mode() or self._is_auto_mode()
        if comic and self.ocr_device == "cuda":
            return True
        if not self._ocr_prefers_gpu():
            return False
        manga_only = self._is_comic_mode() and self._use_manga_ocr(comic_mode=True)
        return ((not manga_only or config.ocr_profile == "new")
                and directml_device_id() is not None)

    @staticmethod
    def _backend_identity(config: AppConfig) -> tuple:
        backend = selected_backend(config)
        if backend == "embedded":
            return backend, config.embedded_model, config.embedded_compute, config.embedded_memory_mode
        return (backend,)

    def preparation_key(self) -> tuple:
        config = self.config
        identity = self._backend_identity(config)
        route = "parallel"
        if not self.low_vram and config.embedded_memory_mode != "saver" and self._uses_gpu_for_frames():
            if self.embedded is not None and config.embedded_compute != "cpu":
                if self._embedded_gpu_available is None:
                    self._embedded_gpu_available = bool(translation_gpu_candidates())
                if self._embedded_gpu_available:
                    route = "embedded"
            elif identity == ("ollama",) and isinstance(self.translator, GemmaTranslator):
                if (urlsplit(self.translator.ollama_url).hostname in {"localhost", "127.0.0.1", "::1"}
                        and not self.translator.model_name.lower().endswith((":cloud", "-cloud"))):
                    route = "ollama"
        if identity == ("ollama",) and isinstance(self.translator, GemmaTranslator):
            identity += (self.translator.ollama_url, self.translator.model_name,
                         OLLAMA_NUM_CTX, self.translator.api_key)
        gpu_path = ()
        if route != "parallel":
            gpu_path = (self.device, self.ocr_device, config.ocr_compute, config.ocr_profile,
                        config.detection_mode, config.fast_text_overlay, self._use_manga_ocr(comic_mode=True))
        return route, identity, gpu_path

    def prepare_ollama(self, cancelled: Cancelled, on_warmup: Callable[[], None]) -> None:
        assert isinstance(self.translator, GemmaTranslator)
        self.translator.prepare_ollama(cancelled, on_warmup)

    def load_auto_ocr_for_frame(self, frame: np.ndarray) -> bool:
        """Load the OCR branch chosen by Auto and report whether any models were added."""
        if not self._is_auto_mode():
            return False
        _, comic, _, _ = self._resolve_frame_mode(frame)
        self._consume_directml_loss()
        before = (self.detector is not None, self.manga_ocr is not None, len(self.rapid_ocrs))
        self.ensure_loaded(comic_mode=comic)
        return before != (self.detector is not None, self.manga_ocr is not None, len(self.rapid_ocrs))

    def _is_auto_mode(self) -> bool:
        return self.config.detection_mode == AUTO_DETECTION_MODE

    def _is_comic_mode(self, detection_mode: str | None = None) -> bool:
        mode = self.config.detection_mode if detection_mode is None else detection_mode
        return mode != AUTO_DETECTION_MODE and "만화" in mode

    def _vertical_output(self, block: DetectedBlock, detection_mode: str | None = None) -> bool:
        mode = self.config.detection_mode if detection_mode is None else detection_mode
        return (not self.config.force_horizontal_translation and block.vertical
                and mode != COMIC_HORIZONTAL_MODE)

    def _use_manga_ocr(self, *, comic_mode: bool | None = None) -> bool:
        comic = self._is_comic_mode() if comic_mode is None else comic_mode
        return "일본어" in self.config.source_language and comic

    def _resolve_frame_mode(
        self, bgr_img: np.ndarray,
    ) -> tuple[str, bool, ModeChoice | None, float | None]:
        if not self._is_auto_mode():
            mode = self.config.detection_mode
            return mode, self._is_comic_mode(mode), None, None
        t0 = time.perf_counter()
        choice = choose_document_mode(bgr_img)
        elapsed = _elapsed_ms(t0)
        if choice.document:
            return DOCUMENT_MODE, False, choice, elapsed
        return COMIC_VERTICAL_MODE, True, choice, elapsed

    # ------------------------------------------------------------- model loading

    def _get_rapid_ocr(
        self, source_language: str, *, comic_mode: bool | None = None,
    ) -> ComicRecognizer | ScreenRecognizer:
        """Compatibility alias for older test and integration callers."""
        return self._get_multilingual_ocr(source_language, comic_mode=comic_mode)

    def _rapid_key(self, language: str, comic: bool) -> tuple[str, bool, bool, bool, str]:
        return (language, self.config.fast_general_ocr and not comic, comic,
                self._ocr_prefers_gpu(), self.config.ocr_profile)

    def _get_multilingual_ocr(
        self, source_language: str, *, comic_mode: bool | None = None,
    ) -> ComicRecognizer | ScreenRecognizer:
        comic = self._is_comic_mode() if comic_mode is None else comic_mode
        key = self._rapid_key(source_language, comic)
        if key not in self.rapid_ocrs:
            _, fast, _, gpu, profile = key
            try:
                self.rapid_ocrs[key] = self._ocr_factory.create_multilingual_recognizer(
                    source_language, comic=comic, fast_detection=fast, profile=profile, prefer_gpu=gpu,
                    progress=self._ocr_progress, cancelled=self._closed.is_set,
                )
            except Exception:
                self._ocr_creation_failed = True
                raise
        return self.rapid_ocrs[key]

    def _comic_recognizer(self) -> ComicRecognizer:
        if self._use_manga_ocr(comic_mode=True):
            assert self.manga_ocr is not None
            return self.manga_ocr
        return cast(ComicRecognizer, self._get_multilingual_ocr(self.config.source_language, comic_mode=True))

    def ensure_loaded(self, *, comic_mode: bool | None = None) -> None:
        self._consume_directml_loss()
        if comic_mode is None and not self._is_auto_mode():
            comic_mode = self._is_comic_mode()
        if comic_mode is True:
            if self.detector is None:
                self.detector = self._ocr_factory.create_detector(self.ocr_device)
            if self._use_manga_ocr(comic_mode=True):
                if self.manga_ocr is None:
                    try:
                        self.manga_ocr = self._ocr_factory.create_japanese_recognizer(
                            self.config.ocr_profile, self.ocr_device, self._ocr_prefers_gpu(),
                            progress=self._ocr_progress, cancelled=self._closed.is_set,
                        )
                    except Exception:
                        self._ocr_creation_failed = True
                        raise
            else:
                self._get_multilingual_ocr(self.config.source_language, comic_mode=True)
        elif comic_mode is False:
            self._get_multilingual_ocr(self.config.source_language, comic_mode=False)
        if not self.config.fast_text_overlay and self.inpainter is None:
            self.inpainter = self._ocr_factory.create_restorer(self.device)

    def _consume_directml_loss(self) -> None:
        # Keep fallback state, including a replacement Small GPU on the losing adapter.
        lost = {id(engine) for engine in (*self.rapid_ocrs.values(), self.manga_ocr)
                if getattr(engine, "directml_lost", False) is True}
        # A failed constructor cannot report partially released DirectML sessions.
        failed = self._ocr_creation_failed
        self._ocr_creation_failed = False
        if not lost and not failed:
            return

        def should_drop(engine):
            if id(engine) in lost:
                engine.directml_lost = False
                if not failed:
                    return False
            return getattr(engine, "directml_active", False) is True

        for key in list(self.rapid_ocrs):
            if should_drop(self.rapid_ocrs[key]):
                del self.rapid_ocrs[key]
        if should_drop(self.manga_ocr):
            self.manga_ocr = None
        gc.collect()

    def _release_ocr(self, *, reset: bool) -> None:
        comic = not reset and (self._is_auto_mode() or self._is_comic_mode())
        manga = comic and self._use_manga_ocr(comic_mode=True)
        keep = set()
        if not reset and not self._is_comic_mode():
            keep.add(self._rapid_key(self.config.source_language, False))
        if comic and not manga:
            keep.add(self._rapid_key(self.config.source_language, True))

        drop_manga = not manga and self.manga_ocr is not None
        # DirectML 세션을 일부만 해제하면 남은 세션 실행 시 접근 위반이 발생할 수 있다.
        released = bool(self.rapid_ocrs.keys() - keep) or (drop_manga and self.ocr_device != "cuda")
        if released:
            self.rapid_ocrs.clear()
            if self.ocr_device != "cuda":
                drop_manga = self.manga_ocr is not None
        if not comic and self.detector is not None:
            self.detector = None
            released = True
        if drop_manga:
            self.manga_ocr = None
            released = True
        if released:
            gc.collect()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()

    def update_config(self, config: AppConfig) -> None:
        previous_low_vram = self.low_vram
        rebuild_backend = self._backend_identity(config) != self._backend_identity(self.config)
        if rebuild_backend:
            translator, embedded = self._translator_factory(config)
            self._close_backend()
            self.translator, self.embedded = translator, embedded
            self._embedded_gpu_available = None
        if (rebuild_backend or config.use_gpu != self.config.use_gpu
                or config.embedded_memory_mode != self.config.embedded_memory_mode):
            gpu = (translation_hardware_profile(hardware_profile).gpu
                   if self.embedded is not None and config.embedded_compute != "cpu" else None)
            self.low_vram = use_vram_saver(config.embedded_memory_mode, gpu)
            self.device = "cuda" if config.use_gpu and torch.cuda.is_available() and not self.low_vram else "cpu"
            self.inpainter = None
        previous = self.config
        # Load the new translation model before GPU OCR to avoid driver crashes.
        reset = (rebuild_backend or self.low_vram != previous_low_vram
                 or config.ocr_compute != previous.ocr_compute
                 or config.ocr_profile != previous.ocr_profile)
        if reset:
            self.ocr_device = self._ocr_device_for(config)
        self.config = config
        if (reset or config.source_language != previous.source_language
                or config.detection_mode != previous.detection_mode
                or config.fast_general_ocr != previous.fast_general_ocr):
            self._release_ocr(reset=reset)
        if not rebuild_backend:
            update_translation_settings(config, self.translator, self.embedded)

    def request_stop(self) -> None:
        self._closed.set()
        if (embedded := self.embedded) is not None:
            embedded.request_stop()

    def close(self) -> None:
        self.request_stop()
        try:
            self._close_backend()
        finally:
            self._release_ocr(reset=True)

    def _close_backend(self) -> None:
        if close := getattr(self.translator, "close", None):
            close()
        if self.embedded is not None:
            self.embedded.close()

    # ------------------------------------------------------------ frame process

    def process_frame(
        self, bgr_img: np.ndarray, cancelled: Cancelled = lambda: False, dpr: float = 1.0,
    ) -> PipelineResult | None:
        with ExitStack() as stack:
            return self._process_frame(bgr_img, cancelled, stack, dpr=dpr)

    def _process_frame(
        self, bgr_img: np.ndarray, cancelled: Cancelled, stack: ExitStack, dpr: float = 1.0,
    ) -> PipelineResult | None:
        job = _FrameJob(stack, cancelled)
        if cancelled():
            return None
        effective_mode, comic_mode, mode_choice, mode_select_ms = self._resolve_frame_mode(bgr_img)
        job.detection_mode = effective_mode
        job.comic_mode = comic_mode
        job.mode_choice = mode_choice
        if mode_select_ms is not None and mode_choice is not None:
            job.timings["mode_select"] = mode_select_ms
            job.timings["mode_auto_document"] = int(mode_choice.document)
        if cancelled():
            return None
        self.ensure_loaded(comic_mode=comic_mode)
        if cancelled():
            return None

        if comic_mode:
            recognized = self._recognize_comic(bgr_img, job)
        else:
            recognized = self._recognize_screen(bgr_img, job)
        if recognized is None:
            return None
        mask, blocks, block_filter = recognized
        if (comic_mode or blocks) and cancelled():
            return None
        if not blocks:
            return job.result()

        if self.config.fast_text_overlay:
            # Fast comic detection skips mask refinement.
            return self._compose_text_overlay(
                bgr_img, blocks, block_filter, job, source_mask=None if comic_mode else mask,
            )
        return self._compose_restored_patch(bgr_img, mask, blocks, block_filter, job, dpr=dpr)

    def _translate(self, blocks: list[DetectedBlock], cancelled: Cancelled) -> tuple[list[str], float]:
        if cancelled():
            return [], 0.0
        start = time.perf_counter()
        texts = [block.text for block in blocks]

        if isinstance(self.translator, GemmaTranslator):
            limits = dict(max_chars=400, max_blocks=4) if self.low_vram else {}
            translated = self.translator.translate_batch(texts, cancelled=cancelled, **limits)
        elif not self.low_vram:
            translated = self.translator.translate_batch(texts)
        else:
            translated = []
            for batch in compact_translation_batches(texts):
                if cancelled():
                    return [], 0.0
                translated.extend(self.translator.translate_batch(batch))

        elapsed = _elapsed_ms(start)
        # _rendered_block relies on exact source equality for M2M100 fallbacks.
        machine = isinstance(self.translator, MachineTranslator)
        return [
            text if machine and i < len(blocks) and text == blocks[i].text else _normalize_ellipsis(text)
            for i, text in enumerate(translated)
        ], elapsed

    def _recognize_comic(
        self, bgr_img: np.ndarray, job: _FrameJob,
    ) -> tuple[np.ndarray, list[DetectedBlock], FrameOCRFilter] | None:
        assert self.detector is not None
        t0 = time.perf_counter()
        mask, blocks = self.detector.detect(
            bgr_img, source_language=self.config.source_language,
            refine_text_mask=not self.config.fast_text_overlay,
        )
        job.timings["detect"] = _elapsed_ms(t0)
        block_filter = FrameOCRFilter(blocks)
        if not blocks:
            return mask, blocks, block_filter
        if job.cancelled():
            return None

        t1 = time.perf_counter()
        ocr = self._comic_recognizer()
        ocr.reset_comic_timings()
        if len(blocks) <= COMIC_OCR_BATCH:
            blocks = block_filter.filter_recognized(ocr.recognize_blocks(bgr_img, blocks))
        else:
            # Keep overlapping candidates together, even across OCR batches.
            recognized: list[DetectedBlock] = []
            pending: list[DetectedBlock] = []
            group_ends = set(block_filter.recognition_group_ends(blocks, COMIC_OCR_BATCH))
            for offset in range(0, len(blocks), COMIC_OCR_BATCH):
                if job.cancelled():
                    return None
                end = min(offset + COMIC_OCR_BATCH, len(blocks))
                pending.extend(ocr.recognize_blocks(bgr_img, blocks[offset:end]))
                if end not in group_ends:
                    continue
                batch = block_filter.filter_recognized(pending)
                pending.clear()
                if job.cancelled():
                    return None
                if batch:
                    recognized.extend(batch)
                    job.submit_translation(lambda items: self._translate(items, job.cancelled), batch)
            blocks = recognized
        job.timings["ocr"] = _elapsed_ms(t1)
        job.timings.update(ocr.get_comic_timings())
        return mask, blocks, block_filter

    def _recognize_screen(
        self, bgr_img: np.ndarray, job: _FrameJob,
    ) -> tuple[np.ndarray, list[DetectedBlock], FrameOCRFilter]:
        t0 = time.perf_counter()
        rapid = cast(ScreenRecognizer, self._get_multilingual_ocr(self.config.source_language, comic_mode=False))
        mask, blocks = rapid.detect_and_recognize_general(bgr_img)
        block_filter = FrameOCRFilter(blocks)
        blocks = suppress_document_furigana(block_filter.filter_recognized(blocks))
        job.timings["detect_ocr"] = _elapsed_ms(t0)
        job.timings["ocr_directml"] = int(rapid.general_gpu_active)
        return mask, blocks, block_filter

    def _rendered_block(self, block: DetectedBlock, translated: str, *,
                        custom_color: tuple[int, int, int] | None,
                        source_mask: np.ndarray | None = None,
                        frame_size: tuple[int, int] | None = None,
                        detection_mode: str | None = None,
                        comic_mode: bool | None = None) -> RenderedBlock:
        machine = isinstance(self.translator, MachineTranslator)
        effective_comic = self._is_comic_mode(detection_mode) if comic_mode is None else comic_mode
        layout = None
        fast_document = self.config.fast_text_overlay and not effective_comic and source_mask is not None
        if source_mask is not None or (block.lines and not block.vertical):
            layout = measure_source_layout(
                source_mask, block.xyxy, block.lines, block.vertical,
                prefer_left=not effective_comic,
                frame_size=frame_size, align_rows=fast_document,
            )
        return RenderedBlock(
            xyxy=block.xyxy,
            source_text=block.text,
            translated_text=translated,
            vertical=self._vertical_output(block, detection_mode=detection_mode),
            fg_rgb=block.fg_rgb,
            bg_rgb=block.bg_rgb,
            group_language=self.config.target_language if not effective_comic and not block.vertical else "",
            source_layout=layout, match_source_width=fast_document and not block.vertical,
            preserve_source=machine and translated == block.text,
            widen_horizontal=self.config.force_horizontal_translation and block.vertical,
            vertical_rtl=self.config.vertical_rtl,
            preserve_color=self.config.preserve_source_color,
            custom_color=custom_color,
        )

    def _rendered_blocks(self, blocks: list[DetectedBlock], translations: list[str],
                         block_filter: FrameOCRFilter, width: int, height: int,
                         source_mask: np.ndarray | None = None, *,
                         detection_mode: str | None = None,
                         comic_mode: bool | None = None) -> list[RenderedBlock]:
        custom_color = parse_text_color(self.config.custom_text_color)
        rendered = [
            self._rendered_block(
                block, translated, custom_color=custom_color, source_mask=source_mask,
                frame_size=(width, height),
                detection_mode=detection_mode, comic_mode=comic_mode,
            )
            for block, translated in block_filter.filter_translated(blocks, translations)
        ]
        allocate_horizontal_bounds(rendered, width, height,
                                   self.config.horizontal_expand_ratio, self.config.horizontal_expand_auto,
                                   self.config.horizontal_text_alignment)
        return rendered

    def _record_translator_device(self, timings: dict[str, float]) -> None:
        if isinstance(self.translator, MachineTranslator):
            timings["machine_cuda"] = int(self.translator.active_device == "CUDA")
        # The pipeline owns the embedded llama.cpp engine; report where it runs.
        backend = getattr(self.embedded, "active_backend", "")
        if isinstance(backend, str) and backend:
            timings["llm_rocm"] = int(backend.startswith("ROCm"))
            timings["llm_cpu"] = int(backend == "CPU")

    def _compose_text_overlay(
        self, bgr_img: np.ndarray, blocks: list[DetectedBlock], block_filter: FrameOCRFilter, job: _FrameJob,
        *, source_mask: np.ndarray | None = None,
    ) -> PipelineResult | None:
        if job.translations:
            translated, job.timings["translate"] = job.collect_translations()
        else:
            translated, job.timings["translate"] = self._translate(blocks, job.cancelled)
        if job.cancelled():
            return None
        self._record_translator_device(job.timings)
        h, w = bgr_img.shape[:2]
        if source_mask is not None and source_mask.shape != (h, w):
            source_mask = None
        return job.result(
            blocks=self._rendered_blocks(
                blocks, translated, block_filter, w, h, source_mask=source_mask,
                detection_mode=job.detection_mode, comic_mode=job.comic_mode,
            ),
            text_overlay=True,
        )

    def _compose_restored_patch(
        self, bgr_img: np.ndarray, mask: np.ndarray, blocks: list[DetectedBlock],
        block_filter: FrameOCRFilter, job: _FrameJob, dpr: float = 1.0,
    ) -> PipelineResult | None:
        assert self.inpainter is not None
        if not job.translations:
            # Translate while LaMa restores the background.
            job.submit_translation(lambda items: self._translate(items, job.cancelled), blocks)
        t3 = time.perf_counter()
        h, w = bgr_img.shape[:2]
        block_roi_mask = np.zeros((h, w), dtype=np.uint8)
        margin = RESTORE_BLOCK_MARGIN
        for blk in blocks:
            x1, y1, x2, y2 = blk.xyxy
            block_roi_mask[max(0, y1 - margin):min(h, y2 + margin), max(0, x1 - margin):min(w, x2 + margin)] = 255
        filtered_mask = np.bitwise_and(mask, block_roi_mask)

        if job.cancelled():
            return None
        inpainted_bgr, eff_mask = self.inpainter.inpaint(
            bgr_img,
            filtered_mask,
            dilate_px=self.config.mask_dilate,
            roi_padding=self.config.inpaint_padding,
        )
        job.timings["inpaint"] = _elapsed_ms(t3)
        translated, job.timings["translate"] = job.collect_translations()

        if job.cancelled():
            return None
        t4 = time.perf_counter()
        rendered_blocks = self._rendered_blocks(
            blocks, translated, block_filter, w, h, source_mask=filtered_mask,
            detection_mode=job.detection_mode, comic_mode=job.comic_mode,
        )
        patch = build_overlay_patch(
            inpainted_bgr=inpainted_bgr,
            text_mask=eff_mask,
            blocks=rendered_blocks,
            font_path=self.config.font_path,
            min_font_size=self.config.min_font_size,
            max_font_size=self.config.max_font_size,
            target_language=self.config.target_language,
            auto_font_size=self.config.auto_font_size,
            allow_overflow=not self.config.ellipsize_long_text,
            overlay_font_path=self.config.overlay_font_path,
            dpr=dpr,
        )
        job.timings["render"] = _elapsed_ms(t4)
        self._record_translator_device(job.timings)
        return job.result(patch=patch, blocks=rendered_blocks)
