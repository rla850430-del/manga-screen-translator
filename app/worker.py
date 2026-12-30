from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QThread, Signal

from app import diagnostics as diag
from app.capture import (
    FrameSignature, Rect, ScreenCapturer, WindowCaptureBlockedError, frame_signature,
    get_window_rect, is_foreground_window, monitor_scale_for_rect, signature_diff,
)
from app.config import AppConfig
from app.localization import localize, localize_error
from app.pipeline import PipelineResult, TranslationPipeline, preparation_settings


_PREVIOUS_OVERLAY_REFERENCE_TTL = 0.5
_PREPARATION_FAILED = "번역 모델을 준비하지 못했습니다. 설정을 확인한 뒤 F10으로 다시 시도하세요."


class MonitorWorker(QThread):
    """Continuously monitors a target window or screen region and translates changed frames."""

    frame_translated = Signal(object, object, object, object)  # Rect, result, cancellation event, source frame
    frame_invalidated = Signal()
    rect_updated = Signal(object)  # Rect | None
    status_changed = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, config: AppConfig, *, ui_language: str | None = None) -> None:
        super().__init__()
        self._config = replace(config)
        self._ui_language = ui_language or config.ui_language
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wake = threading.Event()
        self._force_refresh = (config.show_overlay or config.background_translation) and config.automatic_translation
        self._invalidate_requested = False
        self._backend_generation = 0
        self._retry_preparation = False
        self._overlay_enabled = config.show_overlay or config.background_translation
        self._frame_cancel = threading.Event()
        # Signature of the composited overlay frame, so the overlay itself is not seen as a change.
        self._overlay_reference: tuple[threading.Event, FrameSignature] | None = None
        self._previous_overlay_reference: tuple[threading.Event, FrameSignature] | None = None
        self._previous_overlay_reference_expires_at = 0.0

        self._mode: str = "region"  # "window" | "region"
        self._target_hwnd: int | None = None
        self._target_rect: Rect | None = None

        self._pipeline = TranslationPipeline(
            self._config, ocr_progress=lambda percent: self.status_changed.emit(
                self._tr("OCR 모델 다운로드 중 · {percent}%").format(percent=percent)
            ),
        )

    def configure_window(self, hwnd: int) -> None:
        with self._lock:
            self._mode = "window"
            self._target_hwnd = hwnd
            self._target_rect = None
            self._invalidate_requested = True
            self._frame_cancel.set()
            self._force_refresh = self._overlay_enabled and self._config.automatic_translation
            self._wake.set()

    def configure_region(self, rect: Rect | None, *, refresh: bool = False) -> None:
        """Change the target atomically, optionally triggering one manual refresh."""
        with self._lock:
            self._mode = "region"
            self._target_hwnd = None
            self._target_rect = rect
            self._invalidate_requested = True
            self._frame_cancel.set()
            self._force_refresh = (self._overlay_enabled and rect is not None
                                   and (self._config.automatic_translation or refresh))
            self._wake.set()

    def update_config(self, config: AppConfig) -> None:
        with self._lock:
            if config == self._config:
                # A refresh also reloads credentials from the existing settings source.
                self._config = replace(config)
                return
            enabled = config.show_overlay or config.background_translation
            if (not enabled and self._overlay_enabled
                    or preparation_settings(config) != preparation_settings(self._config)):
                self._backend_generation += 1
            self._config = replace(config)
            self._overlay_enabled = enabled
            self._invalidate_requested = True
            self._frame_cancel.set()
            self._force_refresh = self._overlay_enabled and config.automatic_translation
            self._wake.set()

    def set_ui_language(self, language: str) -> None:
        with self._lock:
            self._ui_language = language

    def _tr(self, text: str) -> str:
        return localize(self._ui_language, text)

    def set_overlay_enabled(self, enabled: bool) -> None:
        with self._lock:
            if enabled == self._overlay_enabled:
                return
            self._overlay_enabled = enabled
            self._frame_cancel.set()
            self._invalidate_requested = True
            if not enabled:
                self._backend_generation += 1
            self._force_refresh = enabled and self._config.automatic_translation
            self._wake.set()

    def request_refresh(self, *, retry_preparation: bool = False) -> None:
        with self._lock:
            self._force_refresh = self._overlay_enabled
            self._retry_preparation |= self._overlay_enabled and retry_preparation
            self._wake.set()

    def set_overlay_reference(self, frame_event: threading.Event, frame: np.ndarray) -> None:
        signature = frame_signature(frame)
        with self._lock:
            if frame_event is self._frame_cancel and not frame_event.is_set():
                previous = self._overlay_reference
                if previous is not None and previous[0] is frame_event:
                    self._previous_overlay_reference = previous
                    self._previous_overlay_reference_expires_at = time.monotonic() + _PREVIOUS_OVERLAY_REFERENCE_TTL
                self._overlay_reference = (frame_event, signature)

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._frame_cancel.set()
            self._wake.set()
        self._pipeline.request_stop()

    def _take_preparation_retry(self) -> bool:
        with self._lock:
            retry = self._retry_preparation
            self._retry_preparation = False
            return retry

    def _current_target(self) -> tuple[str, int | None, Rect | None, AppConfig, bool, bool]:
        with self._lock:
            self._wake.clear()
            force = self._force_refresh
            self._force_refresh = False
            invalidate = self._invalidate_requested
            self._invalidate_requested = False
            return (
                self._mode,
                self._target_hwnd,
                self._target_rect,
                self._config,
                force,
                invalidate,
            )

    def run(self) -> None:
        capturer = ScreenCapturer()
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="screen-analysis")
        pending: Future[PipelineResult | None] | None = None
        obsolete = self._frame_cancel
        last_seen: FrameSignature | None = None
        reference_frame: np.ndarray | None = None
        reference: FrameSignature | None = None
        last_rect: Rect | None = None
        last_dpr: float | None = None
        last_target = None
        capture_blocked = False
        recheck_blocked = False
        waiting_for_window = False
        dirty = True
        refresh = False
        last_change_ts = 0.0
        pipeline_config = self._pipeline.config
        prepared_key = None
        translation_ready_key = None
        preparation_failed = False
        ollama_ready_for_frame = False

        def preparation_is_current() -> bool:
            with self._lock:
                return (not self._stop_event.is_set() and self._overlay_enabled
                        and not self._invalidate_requested)

        def translation_preparing() -> None:
            if preparation_is_current():
                self.status_changed.emit(self._tr("번역 모델 준비 중…"))

        def preparation_generation() -> int | None:
            with self._lock:
                if preparation_settings(self._config) != preparation_settings(pipeline_config):
                    diag.event("prepare.invalidated")
                    return None
                return self._backend_generation

        def engine_cancelled(generation: int) -> bool:
            with self._lock:
                return (generation != self._backend_generation or self._stop_event.is_set()
                        or not self._overlay_enabled)

        def record_cancel(generation: int) -> None:
            with self._lock:
                changed = generation != self._backend_generation
            diag.event("prepare.invalidated" if changed else "prepare.cancelled")

        def prepare_translation(route: str, *, initial: bool = False) -> bool:
            nonlocal preparation_failed
            diag.event("prepare.begin", initial=initial, route=route)
            generation = preparation_generation()
            if generation is None:
                return False

            def cancelled() -> bool:
                return engine_cancelled(generation)

            if cancelled():
                record_cancel(generation)
                return False
            if initial:
                translation_preparing()
            try:
                if route == "embedded":
                    self._pipeline.embedded.prepare(cancelled=cancelled)
                else:
                    def on_warmup() -> None:
                        if not initial:
                            translation_preparing()

                    self._pipeline.prepare_ollama(cancelled, on_warmup)
            except Exception as exc:
                diag.exception("prepare", exc)
                if not cancelled():
                    diag.event("prepare.failed")
                    preparation_failed = True
                    message = self._tr(_PREPARATION_FAILED)
                    self.status_changed.emit(message)
                    self.error_occurred.emit(message)
                else:
                    record_cancel(generation)
                return False
            if cancelled():
                record_cancel(generation)
                return False
            diag.event("prepare.success")
            return True

        def ocr_failed(exc):
            nonlocal preparation_failed
            diag.exception("ocr.prepare", exc)
            with self._lock:
                cancelled = self._stop_event.is_set() or not self._overlay_enabled
                invalidated = self._invalidate_requested
            if cancelled or invalidated:
                diag.event("prepare.cancelled" if cancelled else "prepare.invalidated")
                return
            diag.event("prepare.failed")
            if preparation_is_current():
                preparation_failed = True
                message = self._tr("OCR 모델을 준비하지 못했습니다. F10으로 다시 시도하거나 감시를 다시 시작하세요.")
                self.status_changed.emit(message)
                self.error_occurred.emit(message)

        def load_ocr() -> bool:
            diag.event("ocr.begin")
            try:
                self._pipeline.ensure_loaded()
            except Exception as exc:
                ocr_failed(exc)
                return False
            device = "unknown"
            if diag.current is not None:
                recognizer = getattr(self._pipeline, "manga_ocr", None)
                # Hayai's fallback device property can initialize a model.
                if recognizer is not None and getattr(recognizer, "using_hayai", True):
                    try:
                        device = recognizer.device
                    except Exception:
                        pass
            diag.event("ocr.end", ocr=device)
            return True

        def prepare_in_pool(engine, generation):
            diag.event("pool.begin")
            try:
                return engine.prepare(cancelled=lambda: engine_cancelled(generation))
            finally:
                diag.event("pool.end")

        def invalidate() -> None:
            nonlocal reference_frame, reference
            obsolete.set()
            with self._lock:
                self._overlay_reference = None
                self._previous_overlay_reference = None
            if reference_frame is not None:
                reference_frame = reference = None
                self.frame_invalidated.emit()

        try:
            preparation_key = self._pipeline.preparation_key()
            while not self._stop_event.is_set():
                mode, hwnd, static_rect, cfg, force, reset = self._current_target()
                retry = self._take_preparation_retry()
                if self._stop_event.is_set():
                    break
                if not self._overlay_enabled:
                    invalidate()
                    if pending is not None and pending.done():
                        pending = None
                    last_seen = None
                    refresh = False
                    ollama_ready_for_frame = False
                    dirty = True
                    self._wake.wait(0.2)
                    continue
                target = (mode, hwnd, static_rect)
                if target != last_target:
                    invalidate()
                    if last_rect is not None:
                        self.rect_updated.emit(None)
                    last_rect = None
                    last_dpr = None
                    last_seen = None
                    last_target = target
                    capture_blocked = recheck_blocked = False
                    refresh = False
                recheck_blocked |= capture_blocked and force
                if reset:
                    invalidate()
                    dirty = True
                    if not hwnd and not cfg.automatic_translation and not (force or refresh or preparation_failed):
                        self.status_changed.emit(self._tr("수동 번역 대기 중 · F10"))
                refresh |= force
                if cfg is not pipeline_config:
                    if pending is not None and not pending.done():
                        # A cancelled frame still owns the old backend until it exits.
                        self._wake.wait(0.12)
                        continue
                    pending = None
                    self._pipeline.update_config(cfg)
                    pipeline_config = cfg
                    key = self._pipeline.preparation_key()
                    if key != preparation_key:
                        preparation_key = key
                        prepared_key = None
                        translation_ready_key = None
                        preparation_failed = False
                        ollama_ready_for_frame = False
                if retry:
                    preparation_failed = False
                if preparation_failed:
                    refresh = False
                    self._wake.wait(0.2)
                    continue

                route = preparation_key[0]
                if (prepared_key != preparation_key and (cfg.automatic_translation or refresh)
                        and (hwnd or static_rect is not None)):
                    with diag.loading(route, pipeline_config):
                        if route in ("embedded", "ollama"):
                            if translation_ready_key != preparation_key:
                                if not prepare_translation(route, initial=True):
                                    continue
                                translation_ready_key = preparation_key
                            if not preparation_is_current():
                                diag.event("prepare.invalidated")
                                continue
                            self.status_changed.emit(self._tr("OCR 모델 준비 중…"))
                            if not load_ocr():
                                continue
                        else:
                            if not capture_blocked:
                                self.status_changed.emit(self._tr("AI 모델 로드 중 (최초 1회)..."))
                            engine = self._pipeline.embedded
                            generation = preparation_generation()
                            if generation is None:
                                continue
                            if engine_cancelled(generation):
                                record_cancel(generation)
                                continue
                            preparation = (pool.submit(copy_context().run, prepare_in_pool, engine, generation)
                                           if engine is not None else None)
                            ocr_ready = load_ocr()
                            if preparation is not None:
                                try:
                                    preparation.result()
                                except Exception as exc:
                                    diag.exception("pool.result", exc)
                                    if ocr_ready and not engine_cancelled(generation):
                                        if not isinstance(exc, (OSError, RuntimeError)):
                                            diag.event("prepare.failed")
                                            raise
                                        diag.event("prepare.failed")
                                        preparation_failed = True
                                        message = self._tr(_PREPARATION_FAILED)
                                        self.status_changed.emit(message)
                                        self.error_occurred.emit(message)
                            if not ocr_ready or preparation_failed:
                                continue
                            if engine_cancelled(generation):
                                record_cancel(generation)
                                continue
                        prepared_key = preparation_key
                    continue
                if force:
                    invalidate()

                if hwnd:
                    rect = get_window_rect(hwnd) if is_foreground_window(hwnd) else None
                    if rect is None and not waiting_for_window and not capture_blocked:
                        self.status_changed.emit(self._tr("선택한 창이 앞에 오면 번역을 재개합니다."))
                    waiting_for_window = rect is None
                else:
                    rect = static_rect

                if rect is None or not rect.is_valid():
                    ollama_ready_for_frame = False
                    invalidate()
                    if last_rect is not None:
                        self.rect_updated.emit(None)
                        last_rect = None
                        last_dpr = None
                    last_seen = None
                    self._wake.wait(0.15)
                    continue

                if not self._overlay_enabled:
                    self._wake.wait(0.2)
                    continue

                capture_reference = None
                if not hwnd:
                    with self._lock:
                        capture_reference = self._overlay_reference
                        captured_at = time.monotonic()
                else:
                    captured_at = time.monotonic()
                try:
                    frame = capturer.grab_selected_window(hwnd, rect) if hwnd else capturer.grab(rect)
                except Exception as exc:
                    diag.exception("capture", exc)
                    ollama_ready_for_frame = False
                    invalidate()
                    if hwnd and last_rect is not None:
                        self.rect_updated.emit(None)
                        last_rect = None
                        last_dpr = None
                        last_seen = None
                    if isinstance(exc, WindowCaptureBlockedError):
                        if not capture_blocked or recheck_blocked:
                            self.error_occurred.emit(self._tr("이 창은 화면 캡처가 막혀 있어 번역할 수 없습니다."))
                            self.status_changed.emit(self._tr("화면 캡처 차단됨"))
                        capture_blocked = True
                        recheck_blocked = False
                        refresh = False
                    else:
                        self.error_occurred.emit(self._tr("화면 캡처 오류: ") + localize_error(self._ui_language, str(exc)))
                    self._wake.wait(0.5)
                    continue

                if hwnd and (not is_foreground_window(hwnd) or get_window_rect(hwnd) != rect):
                    ollama_ready_for_frame = False
                    invalidate()
                    self._wake.wait(0.05)
                    continue

                if capture_blocked and cfg.automatic_translation:
                    self.status_changed.emit(self._tr("감시 중..."))
                capture_blocked = recheck_blocked = False

                dpr = monitor_scale_for_rect(rect)
                if rect != last_rect or dpr != last_dpr:
                    invalidate()
                    self.rect_updated.emit(rect)
                    last_rect = rect
                    last_dpr = dpr
                    last_seen = None
                    dirty = True
                    last_change_ts = time.monotonic()
                    if not cfg.automatic_translation and not refresh:
                        self.status_changed.emit(self._tr("수동 번역 대기 중 · F10"))
                elif hwnd and reset and not cfg.automatic_translation and not refresh:
                    self.status_changed.emit(self._tr("수동 번역 대기 중 · F10"))

                signature = frame_signature(frame)
                changed = reference is not None and signature_diff(signature, reference) >= cfg.diff_threshold
                if not hwnd:
                    with self._lock:
                        overlay_reference = self._overlay_reference
                        if captured_at >= self._previous_overlay_reference_expires_at:
                            self._previous_overlay_reference = None
                        previous_reference = self._previous_overlay_reference
                    matches_current = (
                        overlay_reference is not None and overlay_reference[0] is obsolete
                        and signature_diff(signature, overlay_reference[1]) < cfg.diff_threshold
                    )
                    if matches_current:
                        with self._lock:
                            if self._overlay_reference is overlay_reference:
                                self._previous_overlay_reference = None
                    # A grab can straddle more than one publication.
                    if changed and (matches_current or any(
                        candidate is not None and candidate[0] is obsolete
                        and signature_diff(signature, candidate[1]) < cfg.diff_threshold
                        for candidate in (previous_reference, capture_reference)
                    )):
                        # Treat the matched composite as the original frame for change detection.
                        frame, signature = reference_frame, reference
                        changed = False
                if signature_diff(signature, last_seen) >= cfg.diff_threshold:
                    dirty = True
                    last_change_ts = time.monotonic()
                last_seen = signature
                if changed:
                    invalidate()
                    dirty = True
                    last_change_ts = time.monotonic()
                    if not cfg.automatic_translation and not refresh:
                        self.status_changed.emit(self._tr("수동 번역 대기 중 · F10"))

                if pending is not None and pending.done():
                    with self._lock:
                        current_target = (self._mode, self._target_hwnd, self._target_rect)
                        superseded = not self._overlay_enabled or self._force_refresh or self._invalidate_requested or current_target != target
                    if self._stop_event.is_set():
                        break
                    if not obsolete.is_set() and not superseded:
                        try:
                            result = pending.result()
                            if result is not None:
                                self.frame_translated.emit(rect, result, obsolete, reference_frame)
                                self.status_changed.emit(
                                    self._tr("감시 중 · {count}개 말풍선 번역 완료 ({elapsed:.0f}ms)").format(
                                        count=len(result.blocks), elapsed=result.processing_ms,
                                    )
                                )
                        except Exception as exc:
                            diag.exception("pipeline_result", exc)
                            self.error_occurred.emit(self._tr("번역 파이프라인 오류: ") + localize_error(self._ui_language, str(exc)))
                            self.status_changed.emit(self._tr("오류 발생 (감시 계속 중)"))

                    # A failed Future retains OCR locals through its traceback.
                    pending = None

                settle_at = last_change_ts + cfg.debounce_ms / 1000
                settled = time.monotonic() >= settle_at
                if not settled and not refresh:
                    ollama_ready_for_frame = False
                if pending is None and (refresh or (cfg.automatic_translation and dirty and settled)):
                    if dirty and reference_frame is not None:
                        dirty = False
                    else:
                        if route == "ollama" and not ollama_ready_for_frame:
                            # Check again after initial OCR setup and after every submitted frame.
                            with diag.loading(route, pipeline_config, initial=False):
                                ollama_ready_for_frame = prepare_translation(route)
                            continue
                        try:
                            added_ocr = (route == "ollama" and preparation_is_current()
                                         and self._pipeline.load_auto_ocr_for_frame(frame))
                        except Exception as exc:
                            ollama_ready_for_frame = False
                            ocr_failed(exc)
                            continue
                        if added_ocr:
                            # Auto mode chooses its OCR model from the screen. Loading it can
                            # take long enough for Ollama to unload the translation model.
                            ollama_ready_for_frame = False
                            continue
                        refresh = dirty = False
                        reference_frame, reference = frame, signature
                        with self._lock:
                            if (self._stop_event.is_set() or not self._overlay_enabled
                                    or self._force_refresh or self._invalidate_requested):
                                continue
                            obsolete = self._frame_cancel = threading.Event()
                        status = self._tr("텍스트 감지 · OCR · 번역")
                        if not cfg.fast_text_overlay:
                            status += self._tr(" · LaMa 복원")
                        self.status_changed.emit(self._tr("{} 중...").format(status))
                        pending = pool.submit(self._pipeline.process_frame, frame, obsolete.is_set, dpr)
                        ollama_ready_for_frame = False
                        pending.add_done_callback(lambda _: self._wake.set())

                next_capture = captured_at + max(120, cfg.capture_interval_ms) / 1000
                if cfg.automatic_translation and dirty and pending is None:
                    next_capture = min(next_capture, settle_at)
                self._wake.wait(max(0, next_capture - time.monotonic()))
        except Exception as exc:
            diag.exception("worker_fatal", exc)
            if not self._stop_event.is_set():
                self.error_occurred.emit(self._tr("워커 치명적 오류: ") + localize_error(self._ui_language, str(exc)))
        finally:
            obsolete.set()
            pool.shutdown(wait=True, cancel_futures=True)
            pending = None
            self._pipeline.close()
            capturer.close()
