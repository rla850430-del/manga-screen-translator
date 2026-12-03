from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QIcon

from app.capture import enable_dpi_awareness
from app.config import APP_ICON, CONFIG_PATH
from app.single_instance import SingleInstance
from app.main_window import MainWindow


def main() -> int:
    smoke_output = Path(sys.argv[2]) if len(sys.argv) == 3 and sys.argv[1] == "--smoke-test" else None
    if smoke_output is not None:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    enable_dpi_awareness()
    app = QApplication(sys.argv)
    app.setApplicationName("MangaScreenTranslator")
    app.setWindowIcon(QIcon(str(APP_ICON)))
    instance = None
    if smoke_output is None:
        instance = SingleInstance(CONFIG_PATH.parent)
        if not instance.acquire():
            return 0
    win = MainWindow()
    if instance is not None:
        instance.activated.connect(win._restore_from_tray)
        app.aboutToQuit.connect(instance.close)
    if smoke_output is not None:
        try:
            from app.config import MODELS_DIR
            from app.vision import ComicTextDetectorEngine, LamaInpainter, MangaOCREngine, RapidOCREngine
            import cv2
            import numpy as np

            frame = np.full((120, 320, 3), 255, dtype=np.uint8)
            cv2.putText(frame, "SCREEN TEXT", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            mask, blocks = RapidOCREngine().detect_and_recognize_general(frame)
            if not blocks:
                raise RuntimeError("OCR did not recognize the test image")
            restored, _ = LamaInpainter(device="cpu").inpaint(frame, mask)
            if restored.shape != frame.shape or not (restored != frame).any():
                raise RuntimeError("LaMa did not inpaint the test image")
            ComicTextDetectorEngine(model_path=MODELS_DIR / "comictextdetector.pt", device="cpu")
            checks = "OK: window, OCR, LaMa and comic detector"
            if server := os.environ.get("MANGA_TRANSLATOR_TEST_OLLAMA"):
                win.edit_ollama_url.setText(server)
                win.btn_refresh_models.click()
                if not win.lbl_ollama_status.text().startswith("Ollama 연결됨") or not win.combo_models.count():
                    raise RuntimeError(win.lbl_ollama_status.text())
                checks += ", Ollama connection button"
            if os.environ.get("MANGA_TRANSLATOR_TEST_UI_LANGUAGE") == "1":
                if win.windowTitle() != "Live Screen Translator" or win.combo_ui_language.currentData() != "en":
                    raise RuntimeError("English interface was not applied")
                if win.combo_target_lang.count() < 100 or win._selected_target_language() != "Romansh":
                    raise RuntimeError("Extended or custom target languages were not loaded")
                checks += ", English UI and custom target language"
            if os.environ.get("MANGA_TRANSLATOR_TEST_UI_LANGUAGE") == "zh":
                if win.windowTitle() != "实时屏幕翻译器" or win.combo_ui_language.currentData() != "zh":
                    raise RuntimeError("Chinese interface was not applied")
                for alias in ("Русский", "러시아어", "Russian"):
                    win.combo_target_lang.completer().setCompletionPrefix(alias)
                    if not win.combo_target_lang.completer().completionCount():
                        raise RuntimeError(f"Missing language suggestion: {alias}")
                    win.combo_target_lang.setEditText(alias)
                    if win._selected_target_language() != "Russian":
                        raise RuntimeError(f"Wrong language selected: {alias}")
                checks += ", Chinese UI and native-language search"
            if os.environ.get("MANGA_TRANSLATOR_TEST_GPU_OCR") == "1":
                from app.vision import DetectedBlock

                gpu_ocr = RapidOCREngine(source_language="English", comic_crops=True)
                gpu_ocr.prepare_gpu()
                if not gpu_ocr.comic_gpu_active:
                    raise RuntimeError("DirectML OCR unavailable")
                line = np.array([[17, 39], [240, 39], [240, 70], [17, 70]])
                block = DetectedBlock((12, 32, 250, 80), [line], False, (0, 0, 0), (255, 255, 255))
                recognized = gpu_ocr._recognize_comic_lines(frame, [block])
                if not recognized or "SCREEN TEXT" not in block.text.upper():
                    raise RuntimeError(f"DirectML line recognition failed: {block.text!r}")
                screen_ocr = RapidOCREngine()
                screen_ocr.prepare_gpu()
                _, screen_blocks = screen_ocr.detect_and_recognize_general(frame)
                if not screen_ocr.general_gpu_active or not screen_blocks:
                    raise RuntimeError("DirectML screen OCR failed")
                checks += ", DirectML comic and screen OCR"
            if os.environ.get("MANGA_TRANSLATOR_TEST_NEW_OCR") == "1":
                from app.ocr_upgrade import HayaiOCREngine, PreferredRapidOCR, directml_device_id
                from app.vision import DetectedBlock
                from app.config import SOURCE_LANGUAGES
                import torch

                general = PreferredRapidOCR(SOURCE_LANGUAGES[2], False)
                if not general._medium or not general.general_gpu_active:
                    raise RuntimeError("New general GPU OCR unavailable")
                _, recognized = general.detect_and_recognize_general(frame)
                if not recognized or "SCREEN TEXT" not in recognized[0].text.upper():
                    raise RuntimeError("New general OCR did not recognize test text")
                checks += ", PP-OCRv6 Medium DirectML"
                del general
                hayai_backend = "cuda" if torch.cuda.is_available() else "directml" if directml_device_id() is not None else None
                if hayai_backend:
                    from PIL import Image, ImageDraw, ImageFont
                    pil = Image.new("RGB", (300, 70), "white")
                    ImageDraw.Draw(pil).text((8, 10), "今日はいい天気ですね", font=ImageFont.truetype(
                        "C:/Windows/Fonts/meiryo.ttc", 24), fill="black")
                    japanese = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
                    block = DetectedBlock((0, 0, 300, 70), [], False, (0, 0, 0), (255, 255, 255))
                    hayai = HayaiOCREngine(backend=hayai_backend)
                    recognized = hayai.recognize_blocks(japanese, [block])
                    if not hayai.using_hayai or hayai.device != hayai_backend or not recognized or "今日はいい天気" not in recognized[0].text:
                        raise RuntimeError(f"New Japanese OCR {hayai_backend} did not recognize test text")
                    checks += ", Hayai " + ("CUDA" if hayai_backend == "cuda" else "DirectML")
                    del hayai
                    if hayai_backend == "cuda":
                        torch.cuda.empty_cache()
            if os.environ.get("MANGA_TRANSLATOR_TEST_CUDA_OCR") == "1":
                cuda_ocr = MangaOCREngine(device="cuda")
                if cuda_ocr.device != "cuda":
                    raise RuntimeError("Manga OCR did not start on CUDA")
                checks += ", Manga OCR CUDA"
            if os.environ.get("MANGA_TRANSLATOR_TEST_MANGA_OCR") == "1":
                MangaOCREngine(device="cpu")
                checks += ", Japanese OCR"
            if os.environ.get("MANGA_TRANSLATOR_TEST_EMBEDDED") == "1":
                from app.embedded_engine import EmbeddedEngine
                from app.translator import GemmaTranslator
                import time

                for selection in os.environ.get("MANGA_TRANSLATOR_TEST_MODELS", "qwen").split(","):
                    engine = EmbeddedEngine(selection, os.environ.get("MANGA_TRANSLATOR_TEST_COMPUTE", "auto"))
                    try:
                        translator = GemmaTranslator(embedded=engine)
                        started = time.monotonic()
                        outputs = translator.translate_batch([
                            "ちょっと待って、どこへ行くの？",
                            "明天一起去看房吧。",
                        ])
                        if not all(any("가" <= ch <= "힣" for ch in text) for text in outputs):
                            raise RuntimeError(f"내장 모델 번역 실패 ({selection}): {outputs}")
                        checks += f", {selection} {engine.active_backend} Korean translation ({time.monotonic() - started:.2f}s): {outputs}"
                    finally:
                        engine.close()
            smoke_output.write_text(checks, encoding="utf-8")
            return 0
        except Exception:
            smoke_output.write_text(traceback.format_exc(), encoding="utf-8")
            return 1
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
