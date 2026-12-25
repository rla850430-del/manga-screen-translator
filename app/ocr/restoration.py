"""Background restoration adapter using TorchScript LaMa."""
from __future__ import annotations

from pathlib import Path
import logging
import traceback

import cv2
import numpy as np
import torch

from app.config import MODELS_DIR
from .acceleration import is_rocm_device


class LamaInpainter:
    """High-quality TorchScript LaMa inpainter running on GPU/CPU over masked ROIs."""

    def __init__(self, model_path: Path | None = None, device: str | None = None) -> None:
        self.model_path = model_path or (MODELS_DIR / "big-lama.pt")
        if not self.model_path.exists():
            raise FileNotFoundError(f"LaMa 인페인팅 모델을 찾을 수 없습니다: {self.model_path}")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # Windows native fopen can reject Unicode paths. Python opens the file first.
        with self.model_path.open("rb") as model_file:
            self.model = torch.jit.load(model_file, map_location=self.device)
        self.model.eval()

    @torch.inference_mode()
    def inpaint(
        self,
        bgr_img: np.ndarray,
        mask: np.ndarray,
        dilate_px: int = 7,
        roi_padding: int = 32,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Erase masked text regions using LaMa on cropped ROIs around connected mask components.
        Returns (inpainted_bgr, effective_binary_mask).
        """
        h, w = bgr_img.shape[:2]
        if mask is None or np.count_nonzero(mask) == 0:
            return bgr_img.copy(), np.zeros((h, w), dtype=np.uint8)

        bin_mask = ((mask > 30).astype(np.uint8)) * 255
        if dilate_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
            bin_mask = cv2.dilate(bin_mask, k, iterations=1)

        group_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (roi_padding * 2, roi_padding * 2))
        grouped = cv2.dilate(bin_mask, group_kernel, iterations=1)
        num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(grouped)

        result = bgr_img.copy()
        used_gpu = self.device.type == "cuda" and num_labels > 1
        completed = False
        try:
            for label_idx in range(1, num_labels):
                x, y, rw, rh, _area = stats[label_idx]
                x1 = max(0, int(x) - roi_padding)
                y1 = max(0, int(y) - roi_padding)
                x2 = min(w, int(x + rw) + roi_padding)
                y2 = min(h, int(y + rh) + roi_padding)

                roi_bgr = result[y1:y2, x1:x2]
                roi_mask = bin_mask[y1:y2, x1:x2]
                if np.count_nonzero(roi_mask) == 0:
                    continue

                try:
                    roi_inpainted = self._run_lama_roi(roi_bgr, roi_mask)
                except Exception as exc:
                    retry_cpu = isinstance(exc, RuntimeError) and is_rocm_device(self.device)
                    if retry_cpu:
                        logging.getLogger(__name__).exception("ROCm LaMa failed; switching to CPU")
                    if self.device.type == "cuda":
                        traceback.clear_frames(exc.__traceback__)
                    if not retry_cpu:
                        raise
                    self.__init__(self.model_path, "cpu")
                    roi_inpainted = self._run_lama_roi(roi_bgr, roi_mask)
                mask_bool = roi_mask > 0
                result[y1:y2, x1:x2][mask_bool] = roi_inpainted[mask_bool]
            completed = True
        finally:
            # Release cached workspaces from varying ROI sizes once per frame.
            if used_gpu:
                try:
                    torch.cuda.empty_cache()
                except RuntimeError:
                    if completed:
                        raise
                    logging.getLogger(__name__).exception("Failed to release LaMa GPU cache")

        return result, bin_mask

    def _run_lama_roi(self, roi_bgr: np.ndarray, roi_mask: np.ndarray) -> np.ndarray:
        rh, rw = roi_bgr.shape[:2]
        max_side = 1024
        scale = 1.0
        if max(rh, rw) > max_side:
            scale = max_side / float(max(rh, rw))
            work_bgr = cv2.resize(
                roi_bgr, (max(8, int(rw * scale)), max(8, int(rh * scale))), interpolation=cv2.INTER_AREA
            )
            work_mask = cv2.resize(
                roi_mask, (work_bgr.shape[1], work_bgr.shape[0]), interpolation=cv2.INTER_NEAREST
            )
        else:
            work_bgr = roi_bgr
            work_mask = roi_mask

        wh, ww = work_bgr.shape[:2]
        pad_h = (8 - wh % 8) % 8
        pad_w = (8 - ww % 8) % 8
        if pad_h or pad_w:
            work_bgr = cv2.copyMakeBorder(work_bgr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            work_mask = cv2.copyMakeBorder(work_mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)

        rgb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_t = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        mask_f = (work_mask > 127).astype(np.float32)
        mask_t = torch.from_numpy(mask_f).unsqueeze(0).unsqueeze(0).to(self.device)

        out = self.model(img_t, mask_t)
        out_np = out[0].detach().cpu().numpy().transpose(1, 2, 0)
        if out_np.max() <= 1.5:
            out_np = out_np * 255.0
        out_np = np.clip(out_np, 0, 255).astype(np.uint8)
        out_np = out_np[:wh, :ww]
        out_bgr = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)

        if scale != 1.0:
            out_bgr = cv2.resize(out_bgr, (rw, rh), interpolation=cv2.INTER_CUBIC)
        return out_bgr
