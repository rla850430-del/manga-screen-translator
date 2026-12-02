"""Verified, on-demand data assets for the newer OCR engines."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Callable

from app.config import CONFIG_PATH
from app.embedded_engine import download_verified_model_file

OCR_MODEL_DIR = CONFIG_PATH.parent / "ocr-models"
HAYAI_REVISION = "90fc61482c33858ee9ea227cd797f6fdff33345c"
HAYAI_BASE_URL = f"https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova/resolve/{HAYAI_REVISION}"
PPOCR_BASE_URL = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6"
HAYAI_FILES = {
    "config.json": (540, "e5cf0e59b888ef29155edb40b28f42184b1e22523fca3b38ba62261e743cb91b"),
    "model.safetensors": (633564960, "3d8c1971cfb7d2e6d8070041389673ceefed5dc597c9cefbc13be54f837f53cf"),
    "tokenizer.json": (1247253, "f8a0a909c628a684fe463094614e236a8b1d3609e7770f77e7beafaf1056bf13"),
    "tokenizer_config.json": (244, "6fb6c69afaedf1275872d3e62e276fd4467bd00da7a84cbbb5566a2cd28f58f6"),
    "preprocessor_config.json": (312, "bd64b7f81adb30a4d6ab4a24cda78ddad3eced0c1dfa6c58d87ed10dd069de95"),
    "processor_config.json": (118, "0da16f576f41bc6ab34f456d2cc2a9ef89b9076d68b9e86b612bfb94da5478cb"),
}
ASSETS = {
    "hayai-supernova": {
        name: {"url": f"{HAYAI_BASE_URL}/{name}", "bytes": size, "sha256": digest}
        for name, (size, digest) in HAYAI_FILES.items()
    },
    "pp-v6-medium": {
        "PP-OCRv6_det_medium.onnx": {
            "url": f"{PPOCR_BASE_URL}/det/PP-OCRv6_det_medium.onnx",
            "bytes": 62119454,
            "sha256": "92078b7355007ccfffcd4c8cd441a3afd4538904d06881b29a155e1e679907c2",
        },
        "PP-OCRv6_rec_medium.onnx": {
            "url": f"{PPOCR_BASE_URL}/rec/PP-OCRv6_rec_medium.onnx",
            "bytes": 76629984,
            "sha256": "eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b",
        },
    },
}


class OCRPreparationCancelled(RuntimeError):
    pass


@lru_cache(maxsize=32)
def _verified(path: Path, size: int, modified_ns: int, digest: str) -> bool:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def _ready(path: Path, metadata: dict) -> bool:
    try:
        stat = path.stat()
        return stat.st_size == metadata["bytes"] and _verified(path, stat.st_size, stat.st_mtime_ns, metadata["sha256"])
    except OSError:
        return False


def ensure_ocr_assets(
    bundle: str, progress: Callable[[int], None] = lambda percent: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> Path:
    folder = OCR_MODEL_DIR / bundle
    files = ASSETS[bundle]
    if cancelled():
        raise OCRPreparationCancelled()
    pending = [(name, metadata) for name, metadata in files.items() if not _ready(folder / name, metadata)]
    total = sum(metadata["bytes"] for _, metadata in pending)
    completed = 0
    for name, metadata in pending:
        if cancelled():
            raise OCRPreparationCancelled()
        size = metadata["bytes"]
        download_verified_model_file(
            metadata, folder / name,
            lambda value: progress((completed * 100 + size * value) // max(1, total)),
            cancelled,
        )
        if cancelled():
            raise OCRPreparationCancelled()
        if not _ready(folder / name, metadata):
            raise RuntimeError(f"OCR asset integrity check failed: {name}")
        completed += size
    return folder
