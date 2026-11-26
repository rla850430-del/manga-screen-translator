from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

from PySide6.QtWidgets import QApplication

from app.capture import enable_dpi_awareness
from app.main_window import MainWindow


def main() -> int:
    smoke_output = Path(sys.argv[2]) if len(sys.argv) == 3 and sys.argv[1] == "--smoke-test" else None
    if smoke_output is not None:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    enable_dpi_awareness()
    app = QApplication(sys.argv)
    app.setApplicationName("MangaScreenTranslator")
    win = MainWindow()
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
