"""Pinned source/setup assets shared by local setup and the frozen build."""
from __future__ import annotations

import hashlib
from pathlib import Path

MODEL_FILES = {
    "big-lama.pt": (
        "https://huggingface.co/signature-ai/big-lama/resolve/0c69ed801efa8bda408da0a9203da9800d0ea9e7/big-lama.pt",
        "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9",
    ),
    "comictextdetector.pt": (
        "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.2.1/comictextdetector.pt",
        "1f90fa60aeeb1eb82e2ac1167a66bf139a8a61b8780acd351ead55268540cccb",
    ),
}

LLAMA_RELEASE = "b12774"
LLAMA_ENGINES = {
    "llama-engine": ("cpu", "44b70b20f3374eec3d16a002beceefef33cc3565678caeb3eea5f6cacba61836"),
    "llama-engine-vulkan": ("vulkan", "d29a16265d26ef7598209caaf1a544cbfa6abe2858c24b0ce4ae6bff87a76f22"),
}

ROCM_ENGINE = ("rocm-10.0", "3c8ed914882c0d1be62ea8174772d61e18deddfc5c316e069e6a05ecd8a9d0f0")

STOCK_OCR_MODELS = (
    "PP-OCRv6_det_small.onnx",
    "PP-OCRv6_rec_small.onnx",
    "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
)


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def engine_url(variant: str) -> str:
    return (
        f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE}/"
        f"llama-{LLAMA_RELEASE}-bin-win-{variant}-x64.zip"
    )


def verify_assets(root: Path) -> None:
    """Fail before freezing if any required model or engine is missing."""
    for folder in LLAMA_ENGINES:
        if not (root / folder / "llama-server.exe").is_file():
            raise FileNotFoundError(f"Missing {folder}/llama-server.exe. Run setup.bat first.")
    for name, (_, expected) in MODEL_FILES.items():
        path = root / "models" / name
        if sha256(path) != expected:
            raise ValueError(f"Model checksum mismatch: {name}")


def prepare_stock_ocr_models() -> Path:
    """Ensure the baseline model files exist before PyInstaller gathers data.

    RapidOCR lazily obtains its own model files. A clean setup may therefore
    need one real, synthetic inference before they are available to bundle.
    The orientation classifier is optional because this app never uses it.
    """
    import rapidocr

    models = Path(rapidocr.__file__).resolve().parent / "models"
    required = STOCK_OCR_MODELS[:2]
    if any(not (models / name).is_file() for name in required):
        import cv2
        import numpy as np
        from app.ocr.rapid import RapidOCREngine

        frame = np.full((120, 320, 3), 255, dtype=np.uint8)
        cv2.putText(frame, "SCREEN TEXT", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        RapidOCREngine().detect_and_recognize_general(frame)
    for name in required:
        if not (models / name).is_file():
            raise FileNotFoundError(f"Could not prepare stock OCR model: {name}")
    return models
