"""Comic text detection backed by the vendored comic-text-detector."""
from __future__ import annotations

import contextlib
import logging
import sys
import types
from pathlib import Path

import numpy as np
import torch

from app.config import MODELS_DIR, THIRD_PARTY_DIR
from .acceleration import is_rocm_device
from .common import DetectedBlock, _clamp_box, _sample_ink_color, _sort_reading_order


@contextlib.contextmanager
def _unsafe_torch_load_ctx():
    """Allow loading legacy YOLOv5/CTD checkpoints under PyTorch >= 2.6."""
    orig_load = torch.load

    def _patched_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    torch.load = _patched_load
    try:
        yield
    finally:
        torch.load = orig_load


class ComicTextDetectorEngine:
    """Wrapper around dmMaze/comic-text-detector."""

    def __init__(
        self,
        model_path: Path | None = None,
        device: str | None = None,
        input_size: int = 1024,
    ) -> None:
        self.model_path = model_path or (MODELS_DIR / "comictextdetector.pt")
        if not self.model_path.exists():
            raise FileNotFoundError(f"텍스트 감지기 모델을 찾을 수 없습니다: {self.model_path}")

        self._input_size = input_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ctd_dir = str(THIRD_PARTY_DIR / "comic_text_detector")
        if ctd_dir not in sys.path:
            sys.path.insert(0, ctd_dir)

        if "torchsummary" not in sys.modules:
            sys.modules["torchsummary"] = types.SimpleNamespace(summary=lambda *a, **k: None)
        if "wandb" not in sys.modules:
            sys.modules["wandb"] = types.SimpleNamespace(init=lambda *a, **k: None)

        for alias, target in (
            ("bool8", np.bool_),
            ("float_", np.float64),
            ("int_", np.int64),
            ("unicode_", np.str_),
        ):
            if not hasattr(np, alias):
                setattr(np, alias, target)

        from inference import TextDetector  # type: ignore
        from utils.textmask import REFINEMASK_INPAINT  # type: ignore

        self._refine_mode = REFINEMASK_INPAINT
        with _unsafe_torch_load_ctx():
            self._detector = TextDetector(
                model_path=str(self.model_path),
                input_size=input_size,
                device=self.device,
                act="leaky",
            )

    def detect(
        self, bgr_img: np.ndarray, source_language: str = "일본어 (만화 세로/가로)", *,
        refine_text_mask: bool = True,
    ) -> tuple[np.ndarray, list[DetectedBlock]]:
        h, w = bgr_img.shape[:2]
        try:
            _mask, mask_refined, blk_list = self._detector(
                bgr_img, refine_mode=self._refine_mode,
                keep_undetected_mask=refine_text_mask, refine_text_mask=refine_text_mask,
            )
        except RuntimeError:
            if not is_rocm_device(self.device):
                raise
            logging.getLogger(__name__).exception("ROCm detector failed; switching to CPU")
            self.__init__(self.model_path, "cpu", self._input_size)
            return self.detect(bgr_img, source_language, refine_text_mask=refine_text_mask)

        blocks: list[DetectedBlock] = []
        for blk in blk_list:
            xyxy = _clamp_box(*blk.xyxy, w=w, h=h)
            if (xyxy[2] - xyxy[0]) < 10 or (xyxy[3] - xyxy[1]) < 10:
                continue
            fg = (
                int(np.clip(getattr(blk, "fg_r", 0), 0, 255)),
                int(np.clip(getattr(blk, "fg_g", 0), 0, 255)),
                int(np.clip(getattr(blk, "fg_b", 0), 0, 255)),
            )
            bg = (
                int(np.clip(getattr(blk, "bg_r", 255), 0, 255)),
                int(np.clip(getattr(blk, "bg_g", 255), 0, 255)),
                int(np.clip(getattr(blk, "bg_b", 255), 0, 255)),
            )
            lines = [np.asarray(line, dtype=np.int32) for line in getattr(blk, "lines", [])]
            # Detector color attributes are often unset. Read the original screenshot
            # using its text segmentation mask instead.
            x1, y1, x2, y2 = xyxy
            ink_mask = mask_refined if mask_refined is not None else _mask
            if ink_mask is not None and ink_mask.shape[:2] == (h, w):
                local_mask = ink_mask[y1:y2, x1:x2]
                if local_mask.ndim == 2:
                    fg = _sample_ink_color(bgr_img[y1:y2, x1:x2], local_mask, fg)

            blocks.append(
                DetectedBlock(
                    xyxy=xyxy,
                    lines=lines,
                    vertical=bool(getattr(blk, "vertical", False)),
                    fg_rgb=fg,
                    bg_rgb=bg,
                )
            )

        blocks = _sort_reading_order(blocks, h, source_language)
        if mask_refined is None:
            mask_refined = np.zeros((h, w), dtype=np.uint8)
        return mask_refined, blocks
