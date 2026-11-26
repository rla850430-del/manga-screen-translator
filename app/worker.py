from __future__ import annotations

import threading
import time
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QThread, Signal

from app.capture import Rect, ScreenCapturer, compute_frame_diff, get_window_rect, is_foreground_window
from app.config import AppConfig
from app.pipeline import PipelineResult, TranslationPipeline


class MonitorWorker(QThread):
    """Continuously monitors a target window or screen region and translates changed frames."""

    frame_translated = Signal(object, object)  # Rect, PipelineResult
    rect_updated = Signal(object)  # Rect | None
    status_changed = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self._config = replace(config)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._paused = False
        self._force_refresh = True

        self._mode: str = "region"  # "window" | "region"
        self._target_hwnd: int | None = None
        self._target_rect: Rect | None = None

        self._pipeline = TranslationPipeline(self._config)

    def configure_window(self, hwnd: int) -> None:
        with self._lock:
            self._mode = "window"
            self._target_hwnd = hwnd
            self._target_rect = None
            self._force_refresh = True

    def configure_region(self, rect: Rect | None) -> None:
        with self._lock:
            self._mode = "region"
            self._target_hwnd = None
            self._target_rect = rect
            self._force_refresh = True

    def update_config(self, config: AppConfig) -> None:
        with self._lock:
            self._config = replace(config)
            self._force_refresh = True

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = paused
        self.status_changed.emit("일시정지됨" if paused else "감시 중...")

    def request_refresh(self) -> None:
        with self._lock:
            self._force_refresh = True

    def stop(self) -> None:
        self._stop_event.set()
        self._pipeline.close()

    def _current_target(self) -> tuple[str, int | None, Rect | None, AppConfig, bool, bool]:
        with self._lock:
            force = self._force_refresh
            self._force_refresh = False
            return (
                self._mode,
                self._target_hwnd,
                self._target_rect,
                self._config,
                self._paused,
                force,
            )

    def run(self) -> None:
        capturer = ScreenCapturer()
        last_seen_frame: np.ndarray | None = None
        last_processed_frame: np.ndarray | None = None
        last_rect: Rect | None = None
        last_target = None
        waiting_for_window = False
        dirty = False
        last_change_ts = 0.0
        pipeline_config = self._pipeline.config

        try:
            self.status_changed.emit("AI 모델 로드 중 (최초 1회)...")
            self._pipeline.ensure_loaded()
            self.status_changed.emit("감시 준비 완료")

            while not self._stop_event.is_set():
                mode, hwnd, static_rect, cfg, paused, force = self._current_target()
                if cfg is not pipeline_config:
                    self._pipeline.update_config(cfg)
                    pipeline_config = cfg

                target = (mode, hwnd, static_rect)
                if target != last_target:
                    last_rect = None
                    last_seen_frame = last_processed_frame = None
                    last_target = target

                if hwnd:
                    rect = get_window_rect(hwnd) if is_foreground_window(hwnd) else None
                    if rect is None and not waiting_for_window:
                        self.status_changed.emit("선택한 창이 앞에 오면 번역을 재개합니다.")
                    waiting_for_window = rect is None
                else:
                    rect = static_rect
                    waiting_for_window = False

                if rect is None or not rect.is_valid():
                    if last_rect is not None:
                        self.rect_updated.emit(None)
                        last_rect = None
                    last_seen_frame = last_processed_frame = None
                    self.msleep(150)
                    continue

                if rect != last_rect:
                    self.rect_updated.emit(rect)
                    last_rect = rect
                    dirty = True
                    last_change_ts = time.monotonic()

                if paused and not force:
                    self.msleep(200)
                    continue

                try:
                    frame = capturer.grab_selected_window(hwnd, rect) if hwnd else capturer.grab(rect)
                except Exception as exc:
                    if hwnd:
                        self.rect_updated.emit(None)
                        last_rect = None
                        last_seen_frame = last_processed_frame = None
                    self.error_occurred.emit(f"화면 캡처 오류: {exc}")
                    self.msleep(500)
                    continue

                if hwnd and not is_foreground_window(hwnd):
                    continue

                diff_seen = compute_frame_diff(frame, last_seen_frame)
                if diff_seen >= cfg.diff_threshold:
                    dirty = True
                    last_change_ts = time.monotonic()
                last_seen_frame = frame

                settled = (time.monotonic() - last_change_ts) * 1000.0 >= cfg.debounce_ms
                diff_processed = compute_frame_diff(frame, last_processed_frame)

                if force or (dirty and settled and diff_processed >= cfg.diff_threshold):
                    dirty = False
                    self.status_changed.emit("텍스트 감지 · OCR · 번역 · LaMa 복원 중...")
                    try:
                        result = self._pipeline.process_frame(frame)
                        with self._lock:
                            current_target = (self._mode, self._target_hwnd, self._target_rect)
                        if (
                            self._stop_event.is_set() or current_target != target
                            or (hwnd and (not is_foreground_window(hwnd) or get_window_rect(hwnd) != rect))
                        ):
                            last_seen_frame = last_processed_frame = None
                            dirty = True
                            continue
                        last_processed_frame = frame
                        self.frame_translated.emit(rect, result)
                        total_ms = sum(result.timings_ms.values())
                        self.status_changed.emit(
                            f"감시 중 · {len(result.blocks)}개 말풍선 번역 완료 ({total_ms:.0f}ms)"
                        )
                    except Exception as exc:
                        if self._stop_event.is_set():
                            break
                        self.error_occurred.emit(f"번역 파이프라인 오류: {exc}")
                        self.status_changed.emit("오류 발생 (감시 계속 중)")

                self.msleep(max(120, cfg.capture_interval_ms))
        except Exception as exc:
            self.error_occurred.emit(f"워커 치명적 오류: {exc}")
        finally:
            self._pipeline.close()
            capturer.close()
