import io
import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer, BaseImageProcessor, BatchFeature, ProcessorMixin

AUTO_PATCH_TIERS = (128, 192, 256, 384, 512)


@lru_cache(maxsize=16384)
def _naflex_target_size(
    height: int,
    width: int,
    max_patches: int = 256,
    patch_size: int = 16,
    min_patches: int = 64,
    max_scale: float = 4.0,
) -> Tuple[int, int, int, int]:
    scale_min, scale_max = 1e-5, max_scale
    while (scale_max - scale_min) >= 1e-5:
        scale = 0.5 * (scale_min + scale_max)
        th = max(patch_size, int(math.ceil(height * scale / patch_size)) * patch_size)
        tw = max(patch_size, int(math.ceil(width * scale / patch_size)) * patch_size)
        if (th // patch_size) * (tw // patch_size) <= max_patches:
            scale_min = scale
        else:
            scale_max = scale

    th = max(patch_size, int(math.ceil(height * scale_min / patch_size)) * patch_size)
    tw = max(patch_size, int(math.ceil(width * scale_min / patch_size)) * patch_size)
    nh, nw = th // patch_size, tw // patch_size

    if nh * nw < min_patches:
        s_min, s_max = scale_min, 100.0
        target_min = min(min_patches, max_patches)
        while (s_max - s_min) >= 1e-5:
            s = 0.5 * (s_min + s_max)
            th = max(patch_size, int(math.ceil(height * s / patch_size)) * patch_size)
            tw = max(patch_size, int(math.ceil(width * s / patch_size)) * patch_size)
            if (th // patch_size) * (tw // patch_size) <= target_min:
                s_min = s
            else:
                s_max = s
        th = max(patch_size, int(math.ceil(height * s_min / patch_size)) * patch_size)
        tw = max(patch_size, int(math.ceil(width * s_min / patch_size)) * patch_size)
        nh, nw = th // patch_size, tw // patch_size

    return th, tw, nh, nw


@lru_cache(maxsize=16384)
def _select_best_max_patches(
    height: int,
    width: int,
    patch_size: int = 16,
    min_patches: int = 64,
    max_scale: float = 4.0,
) -> Tuple[int, int, int]:
    """
    Selects optimal max_patches in {128, 192, 256, 384, 512} and returns
    (tier, n_patches, m_vis_tokens) using exact _naflex_target_size geometry.
    p512 is strictly reserved for massive multi-line blocks or extreme-aspect strips.
    """
    info: Dict[int, Tuple[int, float, int]] = {}
    for mp in AUTO_PATCH_TIERS:
        th, tw, nh, nw = _naflex_target_size(
            height,
            width,
            max_patches=mp,
            patch_size=patch_size,
            min_patches=min_patches,
            max_scale=max_scale,
        )
        m_vis = ((nh + 1) // 2) * ((nw + 1) // 2)
        info[mp] = (nh * nw, min(th / max(1, height), tw / max(1, width)), m_vis)

    n128, s128, m128 = info[128]
    n192, s192, m192 = info[192]
    n256, s256, m256 = info[256]
    n384, s384, m384 = info[384]
    n512, _, m512 = info[512]

    # 1. Saturated at max_scale=4.0 inside p128 -> higher tiers produce identical pixels
    if n128 == n512:
        return 128, n128, m128

    h_safe = max(1, height)
    w_safe = max(1, width)
    aspect = max(h_safe, w_safe) / min(h_safe, w_safe)
    w_over_h = w_safe / h_safe
    is_square = 0.77 <= w_over_h <= 1.30
    is_horizontal = w_over_h > 1.30

    # 2. Short/small crops -> p128 (vertical len_1-4 sweet spot; stricter for horizontal)
    if not is_square:
        if not is_horizontal and s128 >= 1.65 and aspect < 3.8:
            return 128, n128, m128
        if is_horizontal and s128 >= 2.35 and aspect < 3.2:
            return 128, n128, m128

    # 3. Split square vs. non-square for p512:
    #    - Square crops stay strict (s384 < 0.75) -> keeps orient_square + giant square SFX on p384
        if is_square:
            if s384 < 0.75:
                return 512, n512, m512
        else:
            if (
                s384 < 1.05
                or (aspect >= 5.5 and s384 < 1.55)
                or (aspect >= 7.5 and s384 < 2.00)
            ):
                return 512, n512, m512

    # 4. Dense square blocks, long strips, wide horizontal lines, or low-scale crops -> p384
    if n384 > n256:
        if (
            s256 < 1.28
            or (is_square and s256 < 2.20)
            or (is_horizontal and s256 < 1.45)
            or (aspect >= 3.8 and s256 < 1.75)
            or (aspect >= 5.0 and s256 < 2.20)
        ):
            return 384, n384, m384

    # 5. Medium-small dialogue or 4x-saturated <=192 -> p192 (or p128 if identical)
    if n192 == n128:
        return 128, n128, m128
    if n256 == n192:
        return 192, n192, m192
    if not is_square:
        if not is_horizontal and s192 >= 1.55 and aspect < 3.6:
            return 192, n192, m192
        if is_horizontal and s192 >= 1.85 and aspect < 3.0:
            return 192, n192, m192

    return 256, n256, m256


def _peek_image_hw(img_obj) -> Optional[Tuple[int, int]]:
    """Fast header-only (height, width) extraction without full pixel decode."""
    if img_obj is None:
        return None
    if isinstance(img_obj, Image.Image):
        w, h = img_obj.size
        return h, w
    if isinstance(img_obj, np.ndarray):
        return int(img_obj.shape[0]), int(img_obj.shape[1])
    if isinstance(img_obj, dict):
        if img_obj.get("bytes"):
            with Image.open(io.BytesIO(img_obj["bytes"])) as im:
                w, h = im.size
                return h, w
        if img_obj.get("path"):
            with Image.open(img_obj["path"]) as im:
                w, h = im.size
                return h, w
    if isinstance(img_obj, (bytes, bytearray)):
        with Image.open(io.BytesIO(img_obj)) as im:
            w, h = im.size
            return h, w
    if isinstance(img_obj, str):
        with Image.open(img_obj) as im:
            w, h = im.size
            return h, w
    return None


def _decode_image_lazy(img_obj) -> Optional[Tuple[Image.Image, bool]]:
    """Returns (PIL.Image in RGB, should_close)."""
    if img_obj is None:
        return None
    if isinstance(img_obj, Image.Image):
        if img_obj.mode != "RGB":
            return img_obj.convert("RGB"), True
        return img_obj, False
    if isinstance(img_obj, np.ndarray):
        return Image.fromarray(img_obj).convert("RGB"), True
    if isinstance(img_obj, dict):
        if img_obj.get("bytes"):
            return Image.open(io.BytesIO(img_obj["bytes"])).convert("RGB"), True
        if img_obj.get("path"):
            return Image.open(img_obj["path"]).convert("RGB"), True
    if isinstance(img_obj, (bytes, bytearray)):
        return Image.open(io.BytesIO(img_obj)).convert("RGB"), True
    if isinstance(img_obj, str):
        return Image.open(img_obj).convert("RGB"), True
    return None


def _decode_and_patchify_u8(
    img_obj,
    max_patches: Union[int, str] = "auto",
    patch_size: int = 16,
    min_patches: int = 64,
    max_scale: float = 4.0,
) -> Optional[Tuple[np.ndarray, int, int]]:
    res = _decode_image_lazy(img_obj)
    if res is None:
        return None
    img, should_close = res
    try:
        w, h = img.size
        if max_patches == "auto":
            mp, _, _ = _select_best_max_patches(
                h, w, patch_size=patch_size, min_patches=min_patches, max_scale=max_scale
            )
        else:
            mp = int(max_patches)

        th, tw, nh, nw = _naflex_target_size(
            h, w, max_patches=mp, patch_size=patch_size, min_patches=min_patches, max_scale=max_scale
        )
        if (tw, th) != (w, h):
            img = img.resize((tw, th), resample=Image.Resampling.BILINEAR)
            should_close = True
        arr = np.asarray(img, dtype=np.uint8)
    finally:
        if should_close:
            try:
                img.close()
            except Exception:
                pass
    patches_view = arr.reshape(nh, patch_size, nw, patch_size, 3).transpose(0, 2, 1, 3, 4)
    return patches_view, nh, nw


class HayaiImageProcessor(BaseImageProcessor):
    model_input_names = ["pixel_values", "pixel_attention_mask", "spatial_shapes"]

    def __init__(
        self,
        max_patches: Union[int, str] = "auto",
        min_patches: int = 64,
        patch_size: int = 16,
        max_scale: float = 4.0,
        pad_to_multiple_of: int = 8,
        num_workers: int = 4,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.max_patches = "auto" if max_patches == "auto" else int(max_patches)
        self.min_patches = int(min_patches)
        self.patch_size = int(patch_size)
        self.max_scale = float(max_scale)
        self.pad_to_multiple_of = int(pad_to_multiple_of)
        self.num_workers = int(num_workers)

    def select_max_patches(self, image) -> Tuple[int, int]:
        hw = _peek_image_hw(image)
        if hw is None:
            return 128, self.min_patches
        mp, npatch, _ = _select_best_max_patches(
            hw[0], hw[1], patch_size=self.patch_size, min_patches=self.min_patches, max_scale=self.max_scale
        )
        return mp, npatch

    def plan_batches(
        self,
        images,
        batch_size: int = 64,
    ) -> List[Tuple[int, List[int], list]]:
        """
        Groups images by optimal max_patches tier (128, 192, 256, 384, 512) and sorts by
        (decoder_vision_tokens, nh * nw) to minimize both decoder and vision padding.
        """
        if not isinstance(images, (list, tuple)):
            images = [images]
        buckets: Dict[int, List[Tuple[int, int, int]]] = {mp: [] for mp in AUTO_PATCH_TIERS}

        for idx, im in enumerate(images):
            hw = _peek_image_hw(im)
            if hw is None:
                buckets[128].append((idx, self.min_patches // 4, self.min_patches))
            else:
                mp, npatch, m_vis = _select_best_max_patches(
                    hw[0], hw[1], patch_size=self.patch_size, min_patches=self.min_patches, max_scale=self.max_scale
                )
                buckets[mp].append((idx, m_vis, npatch))

        planned: List[Tuple[int, List[int], list]] = []
        for mp in AUTO_PATCH_TIERS:
            items = buckets[mp]
            if not items:
                continue
            items.sort(key=lambda x: (x[1], x[2]))
            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                idxs = [c[0] for c in chunk]
                planned.append((mp, idxs, [images[i] for i in idxs]))
        return planned

    def check_escalation(
        self,
        image,
        pred: str,
        current_max_patches: int,
        max_new_tokens: int = 192,
    ) -> Optional[Tuple[int, int, int]]:
        """
        Ultra-selective escalation (<384 -> 384, or 384 -> 512) ONLY when a crop produces
        genuinely dense text and max_scale=4.0 permits strictly more patches.
        """
        if current_max_patches >= 512:
            return None

        n_chars = len(pred or "")
        hit_cap = n_chars >= int(max_new_tokens * 0.9)
        if current_max_patches == 384:
            if not (hit_cap or n_chars >= 55):
                return None
            target_mp = 512
        else:
            if not (
                hit_cap
                or (current_max_patches == 128 and n_chars >= 22)
                or (current_max_patches == 192 and n_chars >= 27)
                or (current_max_patches == 256 and n_chars >= 32)
            ):
                return None
            target_mp = 384

        hw = _peek_image_hw(image)
        if hw is None:
            return None
        h, w = hw

        _, _, nh_c, nw_c = _naflex_target_size(
            h, w, max_patches=current_max_patches, patch_size=self.patch_size,
            min_patches=self.min_patches, max_scale=self.max_scale,
        )
        _, _, nh_t, nw_t = _naflex_target_size(
            h, w, max_patches=target_mp, patch_size=self.patch_size,
            min_patches=self.min_patches, max_scale=self.max_scale,
        )
        if nh_t * nw_t > nh_c * nw_c:
            m_vis_t = ((nh_t + 1) // 2) * ((nw_t + 1) // 2)
            return target_mp, m_vis_t, nh_t * nw_t
        return None

    def __call__(self, images, **kwargs) -> BatchFeature:
        return self.preprocess(images, **kwargs)

    def preprocess(
        self,
        images,
        max_patches: Optional[Union[int, str]] = None,
        min_patches: Optional[int] = None,
        max_scale: Optional[float] = None,
        return_tensors: Optional[str] = "pt",
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
        num_workers: Optional[int] = None,
        **kwargs,
    ) -> BatchFeature:
        if not isinstance(images, (list, tuple)):
            images = [images]

        raw_mp = max_patches if max_patches is not None else self.max_patches
        mp: Union[int, str] = "auto" if raw_mp == "auto" else int(raw_mp)
        min_p = int(min_patches if min_patches is not None else self.min_patches)
        ms = float(max_scale if max_scale is not None else self.max_scale)
        ps = self.patch_size
        patch_dim = ps * ps * 3
        workers = int(num_workers if num_workers is not None else self.num_workers)

        fn = lambda im: _decode_and_patchify_u8(
            im, max_patches=mp, patch_size=ps, min_patches=min_p, max_scale=ms
        )
        if workers > 1 and len(images) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(images))) as pool:
                decoded = list(pool.map(fn, images))
        else:
            decoded = [fn(im) for im in images]

        valid_indices = [j for j, d in enumerate(decoded) if d is not None]
        mult = max(1, self.pad_to_multiple_of)

        if not valid_indices:
            n_keep = mult
            pv_u8 = np.zeros((0, n_keep, patch_dim), dtype=np.uint8)
            pam = torch.zeros((0, n_keep), dtype=torch.long)
            ss = torch.ones((0, 2), dtype=torch.long)
        else:
            sub_decoded = [decoded[j] for j in valid_indices]
            bsz = len(sub_decoded)
            max_valid = max(nh * nw for _, nh, nw in sub_decoded)
            n_keep = max(mult, ((max_valid + mult - 1) // mult) * mult)

            pv_u8 = np.zeros((bsz, n_keep, patch_dim), dtype=np.uint8)
            pam = torch.zeros((bsz, n_keep), dtype=torch.long)
            ss = torch.empty((bsz, 2), dtype=torch.long)

            for j, (p_view, nh, nw) in enumerate(sub_decoded):
                np_j = nh * nw
                pv_u8[j, :np_j] = p_view.reshape(np_j, patch_dim)
                pam[j, :np_j] = 1
                ss[j, 0] = nh
                ss[j, 1] = nw

        target_dtype = dtype if dtype is not None else torch.float16
        pv_t = torch.from_numpy(pv_u8)
        if device is not None:
            pv_t = pv_t.to(device=device, dtype=target_dtype, non_blocking=True)
            pam = pam.to(device=device, non_blocking=True)
            ss = ss.to(device=device, non_blocking=True)
        else:
            pv_t = pv_t.to(dtype=target_dtype)

        pv_t = pv_t * (2.0 / 255.0) - 1.0

        return BatchFeature(
            data={
                "pixel_values": pv_t,
                "pixel_attention_mask": pam,
                "spatial_shapes": ss,
                "valid_indices": valid_indices,
            },
            tensor_type=None if return_tensors == "pt" else return_tensors,
        )


class HayaiProcessor(ProcessorMixin):
    attributes = ["image_processor", "tokenizer"]
    image_processor_class = "AutoImageProcessor"
    tokenizer_class = "AutoTokenizer"

    def __init__(self, image_processor=None, tokenizer=None, **kwargs):
        if image_processor is None:
            image_processor = HayaiImageProcessor()
        super().__init__(image_processor, tokenizer)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        revision = kwargs.get("revision", None)
        trust_remote_code = kwargs.get("trust_remote_code", True)
        try:
            image_processor = HayaiImageProcessor.from_pretrained(
                pretrained_model_name_or_path, revision=revision, trust_remote_code=trust_remote_code
            )
        except Exception:
            image_processor = HayaiImageProcessor()
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path, revision=revision, trust_remote_code=trust_remote_code
        )
        return cls(image_processor=image_processor, tokenizer=tokenizer)

    def plan_batches(self, images, batch_size: int = 64) -> List[Tuple[int, List[int], list]]:
        return self.image_processor.plan_batches(images, batch_size=batch_size)

    def __call__(
        self,
        images=None,
        text=None,
        max_patches: Optional[Union[int, str]] = None,
        min_patches: Optional[int] = None,
        max_scale: Optional[float] = None,
        return_tensors: Optional[str] = "pt",
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
        num_workers: Optional[int] = None,
        **kwargs,
    ) -> BatchFeature:
        out = BatchFeature()
        if images is not None:
            out.update(
                self.image_processor.preprocess(
                    images,
                    max_patches=max_patches,
                    min_patches=min_patches,
                    max_scale=max_scale,
                    return_tensors=return_tensors,
                    device=device,
                    dtype=dtype,
                    num_workers=num_workers,
                )
            )
        if text is not None and self.tokenizer is not None:
            out.update(self.tokenizer(text, return_tensors=return_tensors, **kwargs))
        return out

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)
