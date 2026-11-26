from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from app.capture import Rect
from app.config import AppConfig, DETECTION_MODES
from app.pipeline import TranslationPipeline
from app.translator import list_ollama_models


def _find_font(candidates: list[str]) -> str:
    for p in candidates:
        if Path(p).exists():
            return p
    raise FileNotFoundError(f"테스트 폰트를 찾을 수 없습니다: {candidates}")


def _composite(bgr_img: np.ndarray, rgba: np.ndarray) -> np.ndarray:
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    fg_bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR).astype(np.float32)
    return (fg_bgr * alpha + bgr_img.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)


def make_synthetic_manga_page(out_path: Path) -> np.ndarray:
    w, h = 720, 900
    y_grad = np.linspace(195, 110, h, dtype=np.uint8)[:, None]
    bg = np.repeat(y_grad, w, axis=1)
    img = np.dstack([bg, bg, bg])
    for offset in range(-h, w, 14):
        cv2.line(img, (offset, 0), (offset + h, h), (150, 150, 150), 1)

    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw.rectangle([24, 24, w - 24, h - 24], outline=(20, 20, 20), width=5)
    draw.ellipse([390, 70, 660, 410], fill=(255, 255, 255), outline=(20, 20, 20), width=4)
    draw.rounded_rectangle([65, 500, 440, 720], radius=36, fill=(255, 255, 255), outline=(20, 20, 20), width=4)

    font_path = _find_font([
        r"C:\Windows\Fonts\YuGothB.ttc",
        r"C:\Windows\Fonts\YuGothM.ttc",
        r"C:\Windows\Fonts\meiryo.ttc",
        r"C:\Windows\Fonts\msgothic.ttc",
    ])
    jp_font = ImageFont.truetype(font_path, 34)
    for i, ch in enumerate("今日はいい"):
        draw.text((555, 125 + i * 44), ch, font=jp_font, fill=(15, 15, 15))
    for i, ch in enumerate("天気ですね"):
        draw.text((485, 125 + i * 44), ch, font=jp_font, fill=(15, 15, 15))
    draw.text((105, 560), "ちょっと待って、", font=jp_font, fill=(15, 15, 15))
    draw.text((105, 615), "どこへ行くの？", font=jp_font, fill=(15, 15, 15))

    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path), bgr)
    return bgr


def make_synthetic_multilingual_screen(out_path: Path) -> np.ndarray:
    """Create a 960x600 synthetic UI/game/article screen with English & Chinese blocks."""
    w, h = 960, 600
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        t = y / float(h)
        img[y, :, 0] = int(48 + 30 * t)
        img[y, :, 1] = int(38 + 45 * t)
        img[y, :, 2] = int(30 + 25 * t)

    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)

    # Dark dialog card (English)
    draw.rounded_rectangle([60, 60, 880, 250], radius=18, fill=(24, 30, 42), outline=(95, 155, 235), width=3)
    # Light article card (Chinese)
    draw.rounded_rectangle([60, 310, 880, 520], radius=18, fill=(245, 246, 250), outline=(180, 185, 195), width=2)

    en_font = ImageFont.truetype(_find_font([r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\segoeuib.ttf"]), 30)
    zh_font = ImageFont.truetype(
        _find_font([r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\malgunbd.ttf"]),
        30,
    )

    draw.text((95, 95), "Warning: The ancient gate will close soon.", font=en_font, fill=(245, 245, 250))
    draw.text((95, 150), "Please gather your party and head north.", font=en_font, fill=(245, 245, 250))

    draw.text((95, 355), "今天天气真不错，我们一起去散步吧。", font=zh_font, fill=(20, 24, 32))
    draw.text((95, 420), "别忘了带上雨伞和地图。", font=zh_font, fill=(20, 24, 32))

    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path), bgr)
    return bgr


def main() -> int:
    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    cfg = AppConfig.load()
    cfg.ollama_url = cfg.ollama_url or "http://localhost:11434"
    models = list_ollama_models(cfg.ollama_url)
    print("Ollama models:", models)
    if models and cfg.model_name not in models:
        cfg.model_name = models[0]

    out_dir = PROJECT_ROOT / "tests"
    out_dir.mkdir(exist_ok=True)
    pipeline = TranslationPipeline(cfg)

    # 1) Test Japanese Manga Mode
    cfg.detection_mode = DETECTION_MODES[0]
    cfg.source_language = "일본어 (만화 세로/가로)"
    cfg.target_language = "한국어"
    pipeline.update_config(cfg)

    jp_img = make_synthetic_manga_page(out_dir / "out_original.png")
    jp_res = pipeline.process_frame(jp_img)
    print("\n[1] Japanese Manga Mode timings:", {k: round(v, 1) for k, v in jp_res.timings_ms.items()})
    for i, b in enumerate(jp_res.blocks, 1):
        print(f"  JP Block {i}: {b.source_text!r} -> {b.translated_text!r}")
    assert len(jp_res.blocks) >= 2 and jp_res.patch is not None
    cv2.imwrite(str(out_dir / "out_translated.png"), _composite(jp_img, jp_res.patch.rgba))

    # 2) Test General Multilingual Mode (Auto: EN + ZH -> KO)
    cfg.detection_mode = DETECTION_MODES[1]
    cfg.source_language = "자동 (영·중·일·유럽어)"
    cfg.target_language = "한국어"
    pipeline.update_config(cfg)

    multi_img = make_synthetic_multilingual_screen(out_dir / "out_multi_original.png")
    multi_res = pipeline.process_frame(multi_img)
    print("\n[2] Multilingual General Mode timings:", {k: round(v, 1) for k, v in multi_res.timings_ms.items()})
    for i, b in enumerate(multi_res.blocks, 1):
        print(f"  Multi Block {i}: {b.source_text!r} -> {b.translated_text!r}")
    assert len(multi_res.blocks) >= 2 and multi_res.patch is not None
    cv2.imwrite(str(out_dir / "out_multi_translated.png"), _composite(multi_img, multi_res.patch.rgba))

    # 3) Smoke test Qt MainWindow & Overlay creation offscreen
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from app.main_window import MainWindow

    qt_app = QApplication.instance() or QApplication([])
    saved_cfg = AppConfig.load()
    win = MainWindow()
    win.overlay.set_patch(Rect(0, 0, multi_img.shape[1], multi_img.shape[0]), multi_res.patch)
    win.close()
    saved_cfg.save()
    qt_app.quit()
    print("\nQt MainWindow & Overlay smoke test PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
