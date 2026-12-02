import contextlib
import copy
import os
import traceback
import warnings
from collections import OrderedDict
from functools import lru_cache, partial, wraps
from types import SimpleNamespace
from typing import Tuple, Optional, List, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel, PretrainedConfig, Siglip2VisionModel, Siglip2VisionConfig
from transformers.activations import ACT2FN

try:
    from .configuration_hayai import HayaiConfig
except ImportError:
    try:
        from configuration_hayai import HayaiConfig
    except ImportError:
        class HayaiConfig(PretrainedConfig):
            model_type = "hayai"

            def __init__(
                self,
                vocab_size: int = 16004,
                d_model: int = 512,
                d_vision: int = 768,
                d_ffn: int = 2048,
                n_layers: int = 12,
                n_vision_layers: int = 12,
                downscale_factor: int = 2,
                num_ids_classes: int = 226,
                text_rope_offset: float = 64.0,
                **kwargs,
            ):
                self.vocab_size = vocab_size
                self.d_model = d_model
                self.d_vision = d_vision
                self.d_ffn = d_ffn
                self.n_layers = n_layers
                self.n_vision_layers = n_vision_layers
                self.downscale_factor = downscale_factor
                self.num_ids_classes = num_ids_classes
                self.text_rope_offset = text_rope_offset
                super().__init__(**kwargs)


def _is_tpu_backend() -> bool:
    try:
        if hasattr(torch, "accelerator") and torch.accelerator.is_available():
            return torch.accelerator.current_accelerator().type == "tpu"
    except Exception:
        pass
    return False


def _probe_enable_gqa() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        dev = torch.device("cuda", torch.cuda.current_device())
        q = torch.zeros(1, 4, 8, 64, device=dev, dtype=torch.float16, requires_grad=True)
        k = torch.zeros(1, 1, 8, 64, device=dev, dtype=torch.float16, requires_grad=True)
        m = torch.zeros(1, 1, 8, 8, device=dev, dtype=torch.float16)
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            out = F.scaled_dot_product_attention(q, k, k, attn_mask=m, enable_gqa=True)
            out.sum().backward()
        return True
    except Exception:
        return False


_IS_TPU = _is_tpu_backend()
_HAS_GQA = _probe_enable_gqa()
_HAS_RMS = hasattr(F, "rms_norm")
TEXT_ROPE_OFFSET = 64.0


def _check_gqa_support() -> bool:
    global _HAS_GQA
    if _HAS_GQA is not None:
        return _HAS_GQA
    if not torch.cuda.is_available():
        _HAS_GQA = False
        return False
    try:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        dev = torch.device("cuda", torch.cuda.current_device())
        need_grad = torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
        q = torch.zeros(1, 4, 8, 64, device=dev, dtype=torch.float16, requires_grad=need_grad)
        k = torch.zeros(1, 1, 8, 64, device=dev, dtype=torch.float16, requires_grad=need_grad)
        m = torch.zeros(1, 1, 8, 8, device=dev, dtype=torch.float16)
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            out = F.scaled_dot_product_attention(q, k, k, attn_mask=m, enable_gqa=True)
            if need_grad:
                out.sum().backward()
        _HAS_GQA = True
    except Exception:
        _HAS_GQA = False
    return _HAS_GQA



def _maybe_compile(fn):
    if (
        _IS_TPU
        or os.environ.get("HAYAI_DISABLE_COMPILE", "0") == "1"
        or os.environ.get("SPACES_ZERO_GPU") == "true"
        or not hasattr(torch, "compile")
    ):
        return fn

    fallback = False

    @wraps(fn)
    def _wrapped(*args, **kwargs):
        nonlocal fallback
        if fallback or torch.is_inference_mode_enabled():
            return fn(*args, **kwargs)
        try:
            return compiled_fn(*args, **kwargs)
        except Exception as e:
            fallback = True
            msg = f"[Inductor Fallback] {fn.__name__} failed compilation ({type(e).__name__}: {e}); using eager execution."
            if os.environ.get("RANK", "0") == "0":
                print(msg, flush=True)
                traceback.print_exc()
            warnings.warn(msg)
            return fn(*args, **kwargs)

    return _wrapped


def _rms(x: torch.Tensor, w, eps: float = 1e-6) -> torch.Tensor:
    if _IS_TPU or (w is not None and w.dtype != x.dtype):
        xf = x.float()
        out = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps))
        if w is not None:
            out = out * w.float()
        return out.to(x.dtype)
    if _HAS_RMS:
        return F.rms_norm(x, (x.shape[-1],), w, eps)
    xf = x.float()
    out = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)
    return out if w is None else out * w


def _ln(x: torch.Tensor, w: Optional[torch.Tensor], b: Optional[torch.Tensor], eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    mean = xf.mean(-1, keepdim=True)
    var = (xf - mean).pow(2).mean(-1, keepdim=True)
    out = (xf - mean) * torch.rsqrt(var + eps)
    if w is not None:
        out = out * w.float()
    if b is not None:
        out = out + b.float()
    return out.to(x.dtype)


def _sdpa_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask=None) -> torch.Tensor:
    hq, hkv = q.shape[1], k.shape[1]
    if hq == hkv:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    if q.device.type == "cuda" and _check_gqa_support():
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
    rep = hq // hkv
    b, _, s, d = k.shape
    k_exp = k.unsqueeze(2).expand(b, hkv, rep, s, d).reshape(b, hq, s, d)
    v_exp = v.unsqueeze(2).expand(b, hkv, rep, s, d).reshape(b, hq, s, d)
    return F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask)


def _P(t):
    if t is None:
        return None
    if type(t) not in (torch.Tensor, nn.Parameter):
        dq = getattr(t, "dequantize", None)
        if callable(dq):
            t = dq()
    return t.detach()


def _is_quantized(model) -> bool:
    return any(type(p) not in (torch.Tensor, nn.Parameter) for p in model.decoder.parameters())


class _VisionStates(list):
    @property
    def shape(self): return self[-1].shape
    @property
    def dtype(self): return self[-1].dtype
    @property
    def device(self): return self[-1].device
    @property
    def ndim(self): return self[-1].ndim
    def size(self, *args): return self[-1].size(*args)
    def to(self, *args, **kwargs): return _VisionStates([t.to(*args, **kwargs) for t in self])
    def detach(self): return _VisionStates([t.detach() for t in self])


@lru_cache(maxsize=512)
def _aa_grid_weights(h: int, w: int, s: int, dev_str: str) -> torch.Tensor:
    dev = torch.device(dev_str)
    n_src = s * s
    eye = torch.eye(n_src, device=dev, dtype=torch.float32).view(1, n_src, s, s)
    w_grid = F.interpolate(eye, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
    return w_grid[0].reshape(n_src, h * w).t().contiguous()


@lru_cache(maxsize=512)
def _aa_grid_weights_dt(h: int, w: int, s: int, dev_str: str, out_dtype: torch.dtype) -> torch.Tensor:
    return _aa_grid_weights(h, w, s, dev_str).to(out_dtype).contiguous()


def batched_antialiased_pos_embed(
    pos_w: torch.Tensor,
    pos_side: int,
    ss_list: List[Tuple[int, int]],
    max_length: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    dev = pos_w.device
    b = len(ss_list)
    n_src = pos_side * pos_side
    if dev.type == "tpu":
        w_batch_cpu = torch.zeros((b, max_length, n_src), dtype=out_dtype)
        for i, (h, w) in enumerate(ss_list):
            hw = h * w
            if hw > 0:
                n_copy = min(hw, max_length)
                w_hw = _aa_grid_weights(h, w, pos_side, "cpu").to(out_dtype)
                w_batch_cpu[i, :n_copy].copy_(w_hw[:n_copy])
        w_batch = w_batch_cpu.to(dev, non_blocking=True)
        return torch.matmul(w_batch, pos_w.reshape(n_src, -1).to(out_dtype))

    dev_str = str(dev)
    w_batch = torch.zeros((b, max_length, n_src), device=dev, dtype=out_dtype)
    for i, (h, w) in enumerate(ss_list):
        hw = h * w
        if hw > 0:
            n_copy = min(hw, max_length)
            w_hw = _aa_grid_weights_dt(h, w, pos_side, dev_str, out_dtype)
            w_batch[i, :n_copy].copy_(w_hw[:n_copy])
    return torch.matmul(w_batch, pos_w.reshape(n_src, -1).to(out_dtype))


@lru_cache(maxsize=None)
def _inv_freq(d_axis: int, theta: float, device_str: str, inference: bool = False) -> torch.Tensor:
    dev = torch.device(device_str)
    return 1.0 / (theta ** (torch.arange(0, d_axis, 2, device=dev).float() / d_axis))


@_maybe_compile
def _compute_2d_mrope_compiled(
    spatial_shapes: torch.Tensor,
    freqs: torch.Tensor,
    m_vision: int,
    n_text: int,
    text_offset: float,
    dtype: torch.dtype,
):
    b = spatial_shapes.shape[0]
    dev = freqs.device
    ss = spatial_shapes if spatial_shapes.device == dev else spatial_shapes.to(dev)
    h, w = ss[:, 0:1], ss[:, 1:2]
    p = torch.arange(m_vision, device=dev)[None]
    wc = w.clamp(min=1)
    y = (p // wc).float()
    x = (p % wc).float()
    ang = torch.cat([y[..., None] * freqs, x[..., None] * freqs], dim=-1)
    ang = torch.where((p < h * w)[..., None], ang, torch.zeros_like(ang))

    t = torch.arange(n_text, device=dev, dtype=torch.float32) + text_offset
    t_ang = torch.outer(t, freqs)
    t_ang = torch.cat([t_ang, t_ang], dim=-1)

    ang = torch.cat([ang, t_ang[None].expand(b, -1, -1)], dim=1)
    return ang.cos().to(dtype), ang.sin().to(dtype)


def compute_batch_2d_mrope_freqs(
    spatial_shapes: torch.Tensor,
    m_vision: int,
    n_text: int,
    d_head: int = 64,
    theta: float = 10000.0,
    device="cuda",
    text_offset: float = TEXT_ROPE_OFFSET,
    dtype: torch.dtype = torch.float32,
):
    dev = torch.device(device)
    d_axis = d_head // 2
    if dev.type == "tpu":
        freqs = 1.0 / (theta ** (torch.arange(0, d_axis, 2, device=dev, dtype=torch.float32) / d_axis))
    else:
        freqs = _inv_freq(d_axis, theta, str(dev), torch.is_inference_mode_enabled())
    return _compute_2d_mrope_compiled(spatial_shapes, freqs, m_vision, n_text, float(text_offset), dtype)


@_maybe_compile
def apply_rotary_emb_2d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    dtype = x.dtype
    c = cos.unsqueeze(2).to(dtype)
    s = sin.unsqueeze(2).to(dtype)
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


@_maybe_compile
def _unshuffle_2x2_gather(
    flat: torch.Tensor,
    base: torch.Tensor,
    h: torch.Tensor,
    w: torch.Tensor,
    ho: torch.Tensor,
    wo: torch.Tensor,
    L: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b = base.shape[0]
    d = flat.shape[-1]
    dev = flat.device

    p = torch.arange(L, device=dev, dtype=torch.long)[None, :]
    woc = wo.clamp(min=1)[:, None]
    oy = p // woc
    ox = p % woc

    h_max = (h - 1).clamp(min=0)[:, None]
    w_max = (w - 1).clamp(min=0)[:, None]

    y0 = torch.minimum(oy * 2, h_max)
    y1 = torch.minimum(oy * 2 + 1, h_max)
    x0 = torch.minimum(ox * 2, w_max)
    x1 = torch.minimum(ox * 2 + 1, w_max)

    w_col = w[:, None]
    b_off = base[:, None]
    idx00 = (b_off + y0 * w_col + x0).reshape(-1)
    idx01 = (b_off + y0 * w_col + x1).reshape(-1)
    idx10 = (b_off + y1 * w_col + x0).reshape(-1)
    idx11 = (b_off + y1 * w_col + x1).reshape(-1)

    idx4 = torch.cat([idx00, idx01, idx10, idx11], dim=0)
    unshuffled = (
        flat.index_select(0, idx4)
        .view(4, b, L, d)
        .permute(1, 2, 3, 0)
        .reshape(b, L, d * 4)
    )
    return unshuffled, idx00, idx01, idx10, idx11


@_maybe_compile
def _pool_2x2_enc_state(
    s_flat: torch.Tensor,
    idx00: torch.Tensor,
    idx01: torch.Tensor,
    idx10: torch.Tensor,
    idx11: torch.Tensor,
    b: int,
    L: int,
    norm_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    d = s_flat.shape[-1]
    p00 = s_flat.index_select(0, idx00)
    p01 = s_flat.index_select(0, idx01)
    p10 = s_flat.index_select(0, idx10)
    p11 = s_flat.index_select(0, idx11)
    pooled = ((p00 + p01 + p10 + p11) * 0.25).view(b, L, d)
    pf = pooled.float()
    return (pf * torch.rsqrt(pf.pow(2).mean(-1, keepdim=True) + eps) * norm_w.float()).to(s_flat.dtype)


@_maybe_compile
def _dw_gather_mix_compiled(
    flat: torch.Tensor,
    base: torch.Tensor,
    h: torch.Tensor,
    w: torch.Tensor,
    L: int,
    dw_weight: torch.Tensor,
    dw_bias: Optional[torch.Tensor],
) -> torch.Tensor:
    b = base.shape[0]
    d = flat.shape[-1]
    dev = flat.device
    dt = flat.dtype

    p = torch.arange(L, device=dev, dtype=torch.long)[None, :]
    w_col = w[:, None]
    woc = w_col.clamp(min=1)
    oy = p // woc
    ox = p % woc

    h_max = (h - 1).clamp(min=0)[:, None]
    w_max = (w - 1).clamp(min=0)[:, None]

    sy0 = (oy - 1).clamp(min=0)
    sy1 = torch.minimum(oy, h_max)
    sy2 = torch.minimum(oy + 1, h_max)

    sx0 = (ox - 1).clamp(min=0)
    sx1 = torch.minimum(ox, w_max)
    sx2 = torch.minimum(ox + 1, w_max)

    b_off = base[:, None]
    r0 = b_off + sy0 * w_col
    r1 = b_off + sy1 * w_col
    r2 = b_off + sy2 * w_col

    idx9 = torch.cat(
        [
            (r0 + sx0).reshape(-1),
            (r0 + sx1).reshape(-1),
            (r0 + sx2).reshape(-1),
            (r1 + sx0).reshape(-1),
            (r1 + sx1).reshape(-1),
            (r1 + sx2).reshape(-1),
            (r2 + sx0).reshape(-1),
            (r2 + sx1).reshape(-1),
            (r2 + sx2).reshape(-1),
        ],
        dim=0,
    )
    gathers = flat.index_select(0, idx9).view(9, b, L, d)
    wt = dw_weight.to(dt)
    acc = (gathers * wt[:, None, None, :]).sum(dim=0)
    if dw_bias is not None:
        acc = acc + dw_bias.to(dt)
    return gathers[4] + acc


@_maybe_compile
def _dsc_projector_body_compiled(
    tokens_3072: torch.Tensor,
    new_shapes: torch.Tensor,
    norm_w: torch.Tensor,
    norm_b: torch.Tensor,
    norm_eps: float,
    mlp_w1: torch.Tensor,
    mlp_w2: torch.Tensor,
    dw_weight: torch.Tensor,
    dw_bias: Optional[torch.Tensor],
    cf_norm_w: torch.Tensor,
    cf_norm_eps: float,
    cf_wqkv: torch.Tensor,
    cf_wo: torch.Tensor,
    cf_flow_gate: torch.Tensor,
    cf_n_heads: int,
    cf_d_head: int,
    out_norm_w: torch.Tensor,
    out_eps: float,
) -> torch.Tensor:
    bb, L, _ = tokens_3072.shape
    dev = tokens_3072.device
    dt = tokens_3072.dtype

    h = _ln(tokens_3072, norm_w, norm_b, norm_eps)
    h = F.linear(F.gelu(F.linear(h, mlp_w1.to(dt))), mlp_w2.to(dt))

    d = h.shape[-1]
    flat = h.reshape(bb * L, d)
    base = torch.arange(bb, device=dev, dtype=torch.long) * L
    ho = new_shapes[:, 0].long()
    wo = new_shapes[:, 1].long()

    p = torch.arange(L, device=dev, dtype=torch.long)[None, :]
    w_col = wo[:, None]
    woc = w_col.clamp(min=1)
    oy = p // woc
    ox = p % woc

    h_max = (ho - 1).clamp(min=0)[:, None]
    w_max = (wo - 1).clamp(min=0)[:, None]

    sy0 = (oy - 1).clamp(min=0)
    sy1 = torch.minimum(oy, h_max)
    sy2 = torch.minimum(oy + 1, h_max)

    sx0 = (ox - 1).clamp(min=0)
    sx1 = torch.minimum(ox, w_max)
    sx2 = torch.minimum(ox + 1, w_max)

    b_off = base[:, None]
    r0 = b_off + sy0 * w_col
    r1 = b_off + sy1 * w_col
    r2 = b_off + sy2 * w_col

    idx9 = torch.cat(
        [
            (r0 + sx0).reshape(-1),
            (r0 + sx1).reshape(-1),
            (r0 + sx2).reshape(-1),
            (r1 + sx0).reshape(-1),
            (r1 + sx1).reshape(-1),
            (r1 + sx2).reshape(-1),
            (r2 + sx0).reshape(-1),
            (r2 + sx1).reshape(-1),
            (r2 + sx2).reshape(-1),
        ],
        dim=0,
    )
    gathers = flat.index_select(0, idx9).view(9, bb, L, d)
    wt = dw_weight.to(dt)
    acc = (gathers * wt[:, None, None, :]).sum(dim=0)
    if dw_bias is not None:
        acc = acc + dw_bias.to(dt)
    h = gathers[4] + acc

    hf = h.float()
    cf_in = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + cf_norm_eps) * cf_norm_w.float()).to(dt)
    qkv = F.linear(cf_in, cf_wqkv.to(dt))
    q, k, v = qkv.view(bb, L, 3, cf_n_heads, cf_d_head).unbind(2)
    mask = VisualCausalFlow.build_dual_causal_mask(new_shapes, L, cf_n_heads, dt)
    attn_out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask
    )
    attn_out = attn_out.transpose(1, 2).reshape(bb, L, d)
    h = h + F.linear(attn_out, cf_wo.to(dt)) * cf_flow_gate.to(dt)

    of = h.float()
    return (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + out_eps) * out_norm_w.float()).to(dt)


@_maybe_compile
def _depth_fusion_compiled(
    idx00: torch.Tensor,
    idx01: torch.Tensor,
    idx10: torch.Tensor,
    idx11: torch.Tensor,
    eps: float,
    wo_w: torch.Tensor,
    depth_logits: torch.Tensor,
    gamma: torch.Tensor,
    out_dtype: torch.dtype,
    norm_w_stack: torch.Tensor,
    *states: torch.Tensor,
) -> torch.Tensor:
    b = states[0].shape[0]
    d = states[0].shape[-1]
    L = idx00.shape[0] // b
    dt = states[0].dtype

    pooled_list = []
    for s in states:
        sf = s.reshape(-1, d)
        p = (
            sf.index_select(0, idx00)
            + sf.index_select(0, idx01)
            + sf.index_select(0, idx10)
            + sf.index_select(0, idx11)
        ) * 0.25
        pooled_list.append(p.view(b, L, d))
    pooled = torch.stack(pooled_list, dim=0)
    pf = pooled.float()
    nw = norm_w_stack.float()[:, None, None, :]
    normed = (pf * torch.rsqrt(pf.pow(2).mean(-1, keepdim=True) + eps) * nw).to(dt)
    P_stack = F.linear(normed, wo_w.to(dt))
    alpha = depth_logits.float().softmax(dim=-1).to(P_stack.dtype)
    mixed = torch.einsum("jl,lbnd->jbnd", alpha, P_stack)
    return (mixed * gamma[:, None, None, :].to(mixed.dtype)).to(out_dtype)


@_maybe_compile
def _compiled_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (normed * weight.float()).to(x.dtype)


@_maybe_compile
def _fused_res_add_rmsnorm(
    x: torch.Tensor,
    sub_out: torch.Tensor,
    res_scale: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    x_next = x + sub_out * res_scale.to(sub_out.dtype)
    xf = x_next.float()
    x_norm = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * norm_weight.float()).to(x_next.dtype)
    return x_next, x_norm


@_maybe_compile
def _fused_res_add_only(x: torch.Tensor, sub_out: torch.Tensor, res_scale: torch.Tensor) -> torch.Tensor:
    return x + sub_out * res_scale.to(sub_out.dtype)


@_maybe_compile
def _fused_depth_res_rmsnorm(
    x: torch.Tensor,
    depth_res_layer: torch.Tensor,
    m_vision: int,
    norm_weight: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    x_vis = x[:, :m_vision] + depth_res_layer.to(x.dtype)
    x_next = torch.cat([x_vis, x[:, m_vision:]], dim=1)
    xf = x_next.float()
    x_norm = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * norm_weight.float()).to(x_next.dtype)
    return x_next, x_norm


@_maybe_compile
def _fused_cat2_cast(w1: torch.Tensor, w2: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return torch.cat([w1.to(dt), w2.to(dt)], dim=0)


@_maybe_compile
def _fused_cat3_cast(w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return torch.cat([w1.to(dt), w2.to(dt), w3.to(dt)], dim=0)


@_maybe_compile
def _swiglu_chunk_act(gu: torch.Tensor) -> torch.Tensor:
    g, u = gu.chunk(2, dim=-1)
    return F.silu(g) * u


@_maybe_compile
def _fused_qkv_split_norm_rope(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    h_q: int,
    h_kv: int,
    d_head: int,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, s, _ = qkv.shape
    dt = qkv.dtype
    q_dim = h_q * d_head
    kv_dim = h_kv * d_head

    q = qkv[..., :q_dim].view(b, s, h_q, d_head)
    k = qkv[..., q_dim:q_dim + kv_dim].view(b, s, h_kv, d_head)
    v = qkv[..., q_dim + kv_dim:].view(b, s, h_kv, d_head).transpose(1, 2).contiguous()

    qf = q.float()
    qf = (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + eps)) * q_norm_w.float()
    kf = k.float()
    kf = (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps)) * k_norm_w.float()

    c = cos.unsqueeze(2).float()
    sn = sin.unsqueeze(2).float()

    q1, q2 = qf.unflatten(-1, (-1, 2)).unbind(-1)
    q_rot = torch.stack((q1 * c - q2 * sn, q1 * sn + q2 * c), dim=-1).flatten(-2).to(dt)

    k1, k2 = kf.unflatten(-1, (-1, 2)).unbind(-1)
    k_rot = torch.stack((k1 * c - k2 * sn, k1 * sn + k2 * c), dim=-1).flatten(-2).to(dt)
    return q_rot, k_rot.transpose(1, 2).contiguous(), v


@_maybe_compile
def _fused_q_norm_rope(
    q_raw: torch.Tensor,
    q_norm_w: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    h_q: int,
    d_head: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    b, sq, _ = q_raw.shape
    dt = q_raw.dtype
    q = q_raw.view(b, sq, h_q, d_head)
    qf = q.float()
    qf = (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + eps)) * q_norm_w.float()

    cq = cos_q.unsqueeze(2).float()
    sq_sin = sin_q.unsqueeze(2).float()
    q1, q2 = qf.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((q1 * cq - q2 * sq_sin, q1 * sq_sin + q2 * cq), dim=-1).flatten(-2).to(dt)


@_maybe_compile
def _fused_kv_split_norm_rope(
    kv_raw: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    h_kv: int,
    d_head: int,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    b, s, _ = kv_raw.shape
    dt = kv_raw.dtype
    kv_dim = h_kv * d_head

    k = kv_raw[..., :kv_dim].view(b, s, h_kv, d_head)
    v = kv_raw[..., kv_dim:].view(b, s, h_kv, d_head).transpose(1, 2).contiguous()

    kf = k.float()
    kf = (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps)) * k_norm_w.float()

    ck = cos.unsqueeze(2).float()
    sk = sin.unsqueeze(2).float()
    k1, k2 = kf.unflatten(-1, (-1, 2)).unbind(-1)
    k_rot = torch.stack((k1 * ck - k2 * sk, k1 * sk + k2 * ck), dim=-1).flatten(-2).to(dt)
    return k_rot.transpose(1, 2).contiguous(), v


def _fused_kv_norm_rope(
    q_raw: torch.Tensor,
    kv_raw: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_offset: int,
    h_q: int,
    h_kv: int,
    d_head: int,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cos_q = cos[:, q_offset:].contiguous()
    sin_q = sin[:, q_offset:].contiguous()
    q_rot = _fused_q_norm_rope(q_raw, q_norm_w, cos_q, sin_q, h_q, d_head, eps)
    k_t, v_t = _fused_kv_split_norm_rope(kv_raw, k_norm_w, cos, sin, h_kv, d_head, eps)
    return q_rot, k_t, v_t


@_maybe_compile
def _depth_mix_gamma(
    P_stack: torch.Tensor,
    depth_logits: torch.Tensor,
    gamma: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    alpha = depth_logits.float().softmax(dim=-1).to(P_stack.dtype)
    mixed = torch.einsum("jl,lbnd->jbnd", alpha, P_stack)
    return (mixed * gamma[:, None, None, :].to(mixed.dtype)).to(out_dtype)


@_maybe_compile
def _vision_ln1_qkv_prep(
    hidden: torch.Tensor,
    ln1_w: torch.Tensor,
    ln1_b: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    bq: torch.Tensor,
    bk: torch.Tensor,
    bv: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = hidden.dtype
    h = _ln(hidden, ln1_w, ln1_b, eps)
    w_qkv = torch.cat([wq.to(dt), wk.to(dt), wv.to(dt)], dim=0)
    b_qkv = torch.cat([bq.to(dt), bk.to(dt), bv.to(dt)], dim=0)
    return h, w_qkv, b_qkv


def _vision_qkv_split(qkv: torch.Tensor, H: int, hd: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, n, _ = qkv.shape
    q, k, v = qkv.view(b, n, 3, H, hd).unbind(2)
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


@_maybe_compile
def _vision_post_attn_ln2(
    hidden: torch.Tensor,
    attn_proj: torch.Tensor,
    ln2_w: torch.Tensor,
    ln2_b: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    h_mid = hidden + attn_proj
    h2 = _ln(h_mid, ln2_w, ln2_b, eps)
    return h_mid, h2


@_maybe_compile
def _vision_gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


@_maybe_compile
def _vit_layer_compiled(
    hidden: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    H: int,
    hd: int,
    eps: float,
    ln1_w: torch.Tensor,
    ln1_b: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    bq: torch.Tensor,
    bk: torch.Tensor,
    bv: torch.Tensor,
    wo: torch.Tensor,
    bo: torch.Tensor,
    ln2_w: torch.Tensor,
    ln2_b: torch.Tensor,
    fc1_w: torch.Tensor,
    fc1_b: torch.Tensor,
    fc2_w: torch.Tensor,
    fc2_b: torch.Tensor,
) -> torch.Tensor:
    b, n, D = hidden.shape
    dt = hidden.dtype
    h = _ln(hidden, ln1_w, ln1_b, eps)
    w_qkv = torch.cat([wq.to(dt), wk.to(dt), wv.to(dt)], dim=0)
    b_qkv = torch.cat([bq.to(dt), bk.to(dt), bv.to(dt)], dim=0)
    qkv = F.linear(h, w_qkv, b_qkv)
    q, k, v = qkv.view(b, n, 3, H, hd).unbind(2)
    a = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attn_mask
    )
    a_flat = a.transpose(1, 2).reshape(b, n, D)
    h_mid = hidden + F.linear(a_flat, wo.to(dt), bo.to(dt))
    h2 = _ln(h_mid, ln2_w, ln2_b, eps)
    mlp_out = F.linear(
        F.gelu(F.linear(h2, fc1_w.to(dt), fc1_b.to(dt)), approximate="tanh"),
        fc2_w.to(dt),
        fc2_b.to(dt),
    )
    return h_mid + mlp_out


@_maybe_compile
def _vit_pre_attn_compiled(
    hidden: torch.Tensor,
    H: int,
    hd: int,
    eps: float,
    ln1_w: torch.Tensor,
    ln1_b: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    bq: torch.Tensor,
    bk: torch.Tensor,
    bv: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, n, D = hidden.shape
    dt = hidden.dtype
    h = _ln(hidden, ln1_w, ln1_b, eps)
    w_qkv = torch.cat([wq.to(dt), wk.to(dt), wv.to(dt)], dim=0)
    b_qkv = torch.cat([bq.to(dt), bk.to(dt), bv.to(dt)], dim=0)
    qkv = F.linear(h, w_qkv, b_qkv)
    q, k, v = qkv.view(b, n, 3, H, hd).unbind(2)
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


@_maybe_compile
def _vit_post_attn_mlp_compiled(
    hidden: torch.Tensor,
    a: torch.Tensor,
    eps: float,
    wo: torch.Tensor,
    bo: torch.Tensor,
    ln2_w: torch.Tensor,
    ln2_b: torch.Tensor,
    fc1_w: torch.Tensor,
    fc1_b: torch.Tensor,
    fc2_w: torch.Tensor,
    fc2_b: torch.Tensor,
) -> torch.Tensor:
    b, _, n, _ = a.shape
    D = hidden.shape[-1]
    dt = hidden.dtype
    a_flat = a.transpose(1, 2).reshape(b, n, D)
    h_mid = hidden + F.linear(a_flat, wo.to(dt), bo.to(dt))
    h2 = _ln(h_mid, ln2_w, ln2_b, eps)
    mlp_out = F.linear(
        F.gelu(F.linear(h2, fc1_w.to(dt), fc1_b.to(dt)), approximate="tanh"),
        fc2_w.to(dt),
        fc2_b.to(dt),
    )
    return h_mid + mlp_out


@_maybe_compile
def _build_split_gqa_masks_compiled(
    vis_lens: torch.Tensor,
    vis_ref: torch.Tensor,
    txt_ref: torch.Tensor,
    g: int,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = vis_lens.device
    b = vis_lens.shape[0]
    m_vision = vis_ref.shape[1]
    n_text = txt_ref.shape[1]
    zero_dt = torch.zeros((), dtype=dtype, device=dev)
    neginf_dt = torch.full((), float("-inf"), dtype=dtype, device=dev)

    pos = torch.arange(m_vision, device=dev)[None, :]
    vis_valid = pos < vis_lens[:, None]
    vis_mask = torch.where(vis_valid[:, None, None, :], zero_dt, neginf_dt).expand(b, 1, m_vision * g, m_vision)

    vis_left = torch.ones((n_text, m_vision), dtype=torch.bool, device=dev)
    txt_tril = torch.tril(torch.ones((n_text, n_text), dtype=torch.bool, device=dev))
    base_txt_bool = torch.cat([vis_left, txt_tril], dim=1).repeat_interleave(g, dim=0)[None, None]
    key_valid = torch.cat(
        [vis_valid, torch.ones((b, n_text), dtype=torch.bool, device=dev)], dim=1
    )[:, None, None, :]
    txt_mask = torch.where(base_txt_bool & key_valid, zero_dt, neginf_dt)
    return vis_mask, txt_mask

@_maybe_compile
def _dec_layer_compiled(
    x_vis: torch.Tensor,
    x_txt: torch.Tensor,
    depth_res_layer: Optional[torch.Tensor],
    vis_mask: Optional[torch.Tensor],
    txt_mask: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    h_q: int,
    h_kv: int,
    d_head: int,
    eps_attn: float,
    eps_ffn: float,
    attn_norm_w: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    w_o: torch.Tensor,
    attn_res_scale: torch.Tensor,
    ffn_norm_w: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    ffn_res_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    b = x_vis.shape[0]
    m_vision = x_vis.shape[1]
    n_text = x_txt.shape[1]
    s = m_vision + n_text
    g = h_q // h_kv
    q_dim = h_q * d_head
    kv_dim = h_kv * d_head

    if depth_res_layer is not None:
        x_vis = x_vis + depth_res_layer.to(x_vis.dtype)
    x = torch.cat([x_vis, x_txt], dim=1)

    dt = x.dtype
    xf = x.float()
    x_norm = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps_attn) * attn_norm_w.float()).to(dt)

    w_qkv = torch.cat([w_q.to(dt), w_k.to(dt), w_v.to(dt)], dim=0)
    qkv = F.linear(x_norm, w_qkv)

    q_raw = qkv[..., :q_dim].view(b, s, h_q, d_head)
    k_raw = qkv[..., q_dim:q_dim + kv_dim].view(b, s, h_kv, d_head)
    v_raw = qkv[..., q_dim + kv_dim:].view(b, s, h_kv, d_head)

    qf = (q_raw.float() * torch.rsqrt(q_raw.float().pow(2).mean(-1, keepdim=True) + eps_attn)) * q_norm_w.float()
    kf = (k_raw.float() * torch.rsqrt(k_raw.float().pow(2).mean(-1, keepdim=True) + eps_attn)) * k_norm_w.float()

    c = cos.unsqueeze(2).float()
    sn = sin.unsqueeze(2).float()
    q1, q2 = qf.unflatten(-1, (-1, 2)).unbind(-1)
    q = torch.stack((q1 * c - q2 * sn, q1 * sn + q2 * c), dim=-1).flatten(-2).to(dt)
    k1, k2 = kf.unflatten(-1, (-1, 2)).unbind(-1)
    k = torch.stack((k1 * c - k2 * sn, k1 * sn + k2 * c), dim=-1).flatten(-2).to(dt)

    k_exp = k.unsqueeze(3).expand(b, s, h_kv, g, d_head).reshape(b, s, h_q, d_head)
    v_exp = v_raw.unsqueeze(3).expand(b, s, h_kv, g, d_head).reshape(b, s, h_q, d_head)

    out_vis = F.scaled_dot_product_attention(
        q[:, :m_vision].transpose(1, 2),
        k_exp[:, :m_vision].transpose(1, 2),
        v_exp[:, :m_vision].transpose(1, 2),
        attn_mask=vis_mask,
    )
    out_txt = F.scaled_dot_product_attention(
        q[:, m_vision:].transpose(1, 2),
        k_exp.transpose(1, 2),
        v_exp.transpose(1, 2),
        attn_mask=txt_mask,
    )

    o_vis = out_vis.transpose(1, 2).reshape(b, m_vision, q_dim)
    o_txt = out_txt.transpose(1, 2).reshape(b, n_text, q_dim)
    attn_out = F.linear(torch.cat([o_vis, o_txt], dim=1), w_o.to(dt))

    x_mid = x + attn_out * attn_res_scale.to(attn_out.dtype)
    xm_f = x_mid.float()
    ffn_in = (xm_f * torch.rsqrt(xm_f.pow(2).mean(-1, keepdim=True) + eps_ffn) * ffn_norm_w.float()).to(dt)
    w_gu = torch.cat([w_gate.to(dt), w_up.to(dt)], dim=0)
    gate, up = F.linear(ffn_in, w_gu).chunk(2, dim=-1)
    ffn_out = F.linear(F.silu(gate) * up, w_down.to(dt))
    x_out = x_mid + ffn_out * ffn_res_scale.to(ffn_out.dtype)
    return x_out[:, :m_vision], x_out[:, m_vision:]

@_maybe_compile
def _dec_last_layer_compiled(
    x_vis: torch.Tensor,
    x_txt: torch.Tensor,
    depth_res_layer: Optional[torch.Tensor],
    txt_mask: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    h_q: int,
    h_kv: int,
    d_head: int,
    eps_attn: float,
    eps_ffn: float,
    attn_norm_w: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    w_o: torch.Tensor,
    attn_res_scale: torch.Tensor,
    ffn_norm_w: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    ffn_res_scale: torch.Tensor,
) -> torch.Tensor:
    b = x_vis.shape[0]
    m_vision = x_vis.shape[1]
    n_text = x_txt.shape[1]
    s = m_vision + n_text
    g = h_q // h_kv
    q_dim = h_q * d_head
    kv_dim = h_kv * d_head

    if depth_res_layer is not None:
        x_vis = x_vis + depth_res_layer.to(x_vis.dtype)
    x = torch.cat([x_vis, x_txt], dim=1)

    dt = x.dtype
    xf = x.float()
    x_norm = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps_attn) * attn_norm_w.float()).to(dt)

    q_raw = F.linear(x_norm[:, m_vision:], w_q.to(dt)).view(b, n_text, h_q, d_head)
    w_kv = torch.cat([w_k.to(dt), w_v.to(dt)], dim=0)
    kv_raw = F.linear(x_norm, w_kv)
    k_raw = kv_raw[..., :kv_dim].view(b, s, h_kv, d_head)
    v_raw = kv_raw[..., kv_dim:].view(b, s, h_kv, d_head)

    qf = (q_raw.float() * torch.rsqrt(q_raw.float().pow(2).mean(-1, keepdim=True) + eps_attn)) * q_norm_w.float()
    cq = cos[:, m_vision:].unsqueeze(2).float()
    sq = sin[:, m_vision:].unsqueeze(2).float()
    q1, q2 = qf.unflatten(-1, (-1, 2)).unbind(-1)
    q_txt = torch.stack((q1 * cq - q2 * sq, q1 * sq + q2 * cq), dim=-1).flatten(-2).to(dt)

    kf = (k_raw.float() * torch.rsqrt(k_raw.float().pow(2).mean(-1, keepdim=True) + eps_attn)) * k_norm_w.float()
    ck = cos.unsqueeze(2).float()
    sk = sin.unsqueeze(2).float()
    k1, k2 = kf.unflatten(-1, (-1, 2)).unbind(-1)
    k = torch.stack((k1 * ck - k2 * sk, k1 * sk + k2 * ck), dim=-1).flatten(-2).to(dt)

    k_exp = k.unsqueeze(3).expand(b, s, h_kv, g, d_head).reshape(b, s, h_q, d_head)
    v_exp = v_raw.unsqueeze(3).expand(b, s, h_kv, g, d_head).reshape(b, s, h_q, d_head)

    out_txt = F.scaled_dot_product_attention(
        q_txt.transpose(1, 2),
        k_exp.transpose(1, 2),
        v_exp.transpose(1, 2),
        attn_mask=txt_mask,
    )
    o_txt = out_txt.transpose(1, 2).reshape(b, n_text, q_dim)

    attn_out = F.linear(o_txt, w_o.to(dt))
    x_mid = x_txt + attn_out * attn_res_scale.to(attn_out.dtype)
    xm_f = x_mid.float()
    ffn_in = (xm_f * torch.rsqrt(xm_f.pow(2).mean(-1, keepdim=True) + eps_ffn) * ffn_norm_w.float()).to(dt)
    w_gu = torch.cat([w_gate.to(dt), w_up.to(dt)], dim=0)
    gate, up = F.linear(ffn_in, w_gu).chunk(2, dim=-1)
    ffn_out = F.linear(F.silu(gate) * up, w_down.to(dt))
    return x_mid + ffn_out * ffn_res_scale.to(ffn_out.dtype)

@_maybe_compile
def _apply_qk_rope_compiled(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dt = q.dtype
    c = cos.unsqueeze(2).float()
    sn = sin.unsqueeze(2).float()
    q1, q2 = q.float().unflatten(-1, (-1, 2)).unbind(-1)
    q_rot = torch.stack((q1 * c - q2 * sn, q1 * sn + q2 * c), dim=-1).flatten(-2).to(dt)
    k1, k2 = k.float().unflatten(-1, (-1, 2)).unbind(-1)
    k_rot = torch.stack((k1 * c - k2 * sn, k1 * sn + k2 * c), dim=-1).flatten(-2).to(dt).transpose(1, 2).contiguous()
    return q_rot, k_rot


@_maybe_compile
def _dec_pre_attn_compiled(
    x: torch.Tensor,
    depth_res_layer: Optional[torch.Tensor],
    h_q: int,
    h_kv: int,
    d_head: int,
    eps: float,
    attn_norm_w: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, s, _ = x.shape
    q_dim = h_q * d_head
    kv_dim = h_kv * d_head

    if depth_res_layer is not None:
        x = x + depth_res_layer.to(x.dtype)

    dt = x.dtype
    xf = x.float()
    x_norm = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * attn_norm_w.float()).to(dt)

    w_qkv = torch.cat([w_q.to(dt), w_k.to(dt), w_v.to(dt)], dim=0)
    qkv = F.linear(x_norm, w_qkv)

    q_raw = qkv[..., :q_dim].view(b, s, h_q, d_head)
    k_raw = qkv[..., q_dim:q_dim + kv_dim].view(b, s, h_kv, d_head)
    v_t = qkv[..., q_dim + kv_dim:].view(b, s, h_kv, d_head).transpose(1, 2).contiguous()
    return x, q_raw, k_raw, v_t

@_maybe_compile
def _dec_post_attn_ffn_compiled(
    x: torch.Tensor,
    attn_ctx: torch.Tensor,
    eps: float,
    w_o: torch.Tensor,
    attn_res_scale: torch.Tensor,
    ffn_norm_w: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    ffn_res_scale: torch.Tensor,
) -> torch.Tensor:
    dt = x.dtype
    attn_out = F.linear(attn_ctx, w_o.to(dt))
    x_mid = x + attn_out * attn_res_scale.to(attn_out.dtype)
    xm_f = x_mid.float()
    ffn_in = (xm_f * torch.rsqrt(xm_f.pow(2).mean(-1, keepdim=True) + eps) * ffn_norm_w.float()).to(dt)
    w_gu = torch.cat([w_gate.to(dt), w_up.to(dt)], dim=0)
    gate, up = F.linear(ffn_in, w_gu).chunk(2, dim=-1)
    ffn_out = F.linear(F.silu(gate) * up, w_down.to(dt))
    return x_mid + ffn_out * ffn_res_scale.to(ffn_out.dtype)


@_maybe_compile
def _dec_last_pre_attn_compiled(
    x: torch.Tensor,
    depth_res_layer: Optional[torch.Tensor],
    h_kv: int,
    d_head: int,
    eps: float,
    attn_norm_w: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    k_norm_w: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, s, _ = x.shape
    kv_dim = h_kv * d_head

    if depth_res_layer is not None:
        x = x + depth_res_layer.to(x.dtype)

    dt = x.dtype
    xf = x.float()
    x_norm = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * attn_norm_w.float()).to(dt)

    w_kv = torch.cat([w_k.to(dt), w_v.to(dt)], dim=0)
    kv_raw = F.linear(x_norm, w_kv)
    k_raw = kv_raw[..., :kv_dim].view(b, s, h_kv, d_head)
    v_t = kv_raw[..., kv_dim:].view(b, s, h_kv, d_head).transpose(1, 2).contiguous()

    kf = k_raw.float()
    k_normed = (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps) * k_norm_w.float()).to(dt)
    return x, x_norm, k_normed, v_t

@_maybe_compile
def _dec_last_post_attn_ffn_compiled(
    x_txt: torch.Tensor,
    out_txt: torch.Tensor,
    h_q: int,
    h_kv: int,
    d_head: int,
    eps: float,
    w_o: torch.Tensor,
    attn_res_scale: torch.Tensor,
    ffn_norm_w: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    ffn_res_scale: torch.Tensor,
) -> torch.Tensor:
    b = x_txt.shape[0]
    n_text = x_txt.shape[1]
    g = h_q // h_kv
    q_dim = h_q * d_head

    dt = x_txt.dtype
    o_txt = out_txt.view(b, h_kv, n_text, g, d_head).permute(0, 2, 1, 3, 4).reshape(b, n_text, q_dim)
    attn_out = F.linear(o_txt, w_o.to(dt))
    x_mid = x_txt + attn_out * attn_res_scale.to(attn_out.dtype)
    xm_f = x_mid.float()
    ffn_in = (xm_f * torch.rsqrt(xm_f.pow(2).mean(-1, keepdim=True) + eps) * ffn_norm_w.float()).to(dt)
    w_gu = torch.cat([w_gate.to(dt), w_up.to(dt)], dim=0)
    gate, up = F.linear(ffn_in, w_gu).chunk(2, dim=-1)
    ffn_out = F.linear(F.silu(gate) * up, w_down.to(dt))
    return x_mid + ffn_out * ffn_res_scale.to(ffn_out.dtype)

_TPU_LAYER_FN_CACHE = {}


def _compile_with_tpu_fallback(fn, tag: str):
    if os.environ.get("HAYAI_TPU_LAYER_COMPILE", "1") != "1" or not hasattr(torch, "compile"):
        return fn
    compiled = torch.compile(fn, backend="tpu", dynamic=False)
    state = {"fn": compiled, "failed": False}

    def _runner(*args):
        if state["failed"]:
            return fn(*args)
        try:
            return state["fn"](*args)
        except Exception as e:
            state["failed"] = True
            print(
                f"[TorchTPU Compile Fallback] {tag} failed ({type(e).__name__}: {e}); "
                "using checkpointed DeferAndFuse.",
                flush=True,
            )
            return fn(*args)

    return _runner


def _tpu_unshuffle_2x2_3d(
    vis_feat: torch.Tensor,
    spatial_shapes: torch.Tensor,
    L: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, mm, d = vis_feat.shape
    dev = vis_feat.device
    dt = vis_feat.dtype
    ss = spatial_shapes.long() if spatial_shapes.device == dev else spatial_shapes.to(dev, dtype=torch.long)
    h, w = ss[:, 0], ss[:, 1]
    ho, wo = (h + 1) // 2, (w + 1) // 2

    p = torch.arange(L, device=dev, dtype=torch.long)[None, :]
    woc = wo.clamp(min=1)[:, None]
    oy = p // woc
    ox = p % woc
    h_max = (h - 1).clamp(min=0)[:, None]
    w_max = (w - 1).clamp(min=0)[:, None]
    y0 = torch.minimum(oy * 2, h_max)
    y1 = torch.minimum(oy * 2 + 1, h_max)
    x0 = torch.minimum(ox * 2, w_max)
    x1 = torch.minimum(ox * 2 + 1, w_max)
    w_col = w[:, None]

    w00 = F.one_hot((y0 * w_col + x0).clamp(0, mm - 1), num_classes=mm).to(dt)
    w01 = F.one_hot((y0 * w_col + x1).clamp(0, mm - 1), num_classes=mm).to(dt)
    w10 = F.one_hot((y1 * w_col + x0).clamp(0, mm - 1), num_classes=mm).to(dt)
    w11 = F.one_hot((y1 * w_col + x1).clamp(0, mm - 1), num_classes=mm).to(dt)

    p00 = torch.bmm(w00, vis_feat)
    p01 = torch.bmm(w01, vis_feat)
    p10 = torch.bmm(w10, vis_feat)
    p11 = torch.bmm(w11, vis_feat)
    tokens_3072 = torch.stack((p00, p01, p10, p11), dim=-1).reshape(b, L, d * 4)
    w_pool = (w00 + w01 + w10 + w11) * 0.25
    new_shapes = torch.stack([ho, wo], dim=1)
    return tokens_3072, new_shapes, w_pool


def _tpu_dw_mix_3d(
    x: torch.Tensor,
    ho: torch.Tensor,
    wo: torch.Tensor,
    L: int,
    dw_weight: torch.Tensor,
    dw_bias: Optional[torch.Tensor],
) -> torch.Tensor:
    dev = x.device
    dt = x.dtype
    p = torch.arange(L, device=dev, dtype=torch.long)[None, :]
    w_col = wo[:, None]
    woc = w_col.clamp(min=1)
    oy = p // woc
    ox = p % woc
    h_max = (ho - 1).clamp(min=0)[:, None]
    w_max = (wo - 1).clamp(min=0)[:, None]

    sy0 = (oy - 1).clamp(min=0)
    sy1 = torch.minimum(oy, h_max)
    sy2 = torch.minimum(oy + 1, h_max)
    sx0 = (ox - 1).clamp(min=0)
    sx1 = torch.minimum(ox, w_max)
    sx2 = torch.minimum(ox + 1, w_max)

    r0 = sy0 * w_col
    r1 = sy1 * w_col
    r2 = sy2 * w_col
    idxs = (
        (r0 + sx0).clamp(0, L - 1),
        (r0 + sx1).clamp(0, L - 1),
        (r0 + sx2).clamp(0, L - 1),
        (r1 + sx0).clamp(0, L - 1),
        (r1 + sx1).clamp(0, L - 1),
        (r1 + sx2).clamp(0, L - 1),
        (r2 + sx0).clamp(0, L - 1),
        (r2 + sx1).clamp(0, L - 1),
        (r2 + sx2).clamp(0, L - 1),
    )
    wt = dw_weight.to(dt)
    acc = torch.zeros_like(x)
    center = None
    for k, idx_k in enumerate(idxs):
        w_k = F.one_hot(idx_k, num_classes=L).to(dt)
        g_k = torch.bmm(w_k, x)
        if k == 4:
            center = g_k
        acc = acc + g_k * wt[k]
    if dw_bias is not None:
        acc = acc + dw_bias.to(dt)
    return center + acc


def _get_tpu_projector_fn(
    L: int,
    norm_eps: float,
    out_eps: float,
    cf_n_heads: int,
    cf_d_head: int,
    cf_eps: float,
):
    key = ("proj", L, norm_eps, out_eps, cf_n_heads, cf_d_head, cf_eps)
    fn = _TPU_LAYER_FN_CACHE.get(key)
    if fn is not None:
        return fn

    def _proj_body(
        visual_features, spatial_shapes,
        norm_w, norm_b, w1, w2, dw_w, dw_b,
        cf_norm_w, cf_wqkv, cf_wo, cf_gate, out_norm_w,
    ):
        tokens_3072, new_shapes, w_pool = _tpu_unshuffle_2x2_3d(visual_features, spatial_shapes, L)
        dt = tokens_3072.dtype
        h = _ln(tokens_3072, norm_w, norm_b, norm_eps)
        h = F.gelu(F.linear(h, w1.to(dt)))
        h = F.linear(h, w2.to(dt))
        h = _tpu_dw_mix_3d(h, new_shapes[:, 0], new_shapes[:, 1], L, dw_w, dw_b)

        bb, _, d = h.shape
        hf = h.float()
        h_cf = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + cf_eps) * cf_norm_w.float()).to(dt)
        qkv = F.linear(h_cf, cf_wqkv.to(dt))
        q, k, v = qkv.view(bb, L, 3, cf_n_heads, cf_d_head).permute(2, 0, 3, 1, 4).unbind(0)
        mask = VisualCausalFlow.build_dual_causal_mask(new_shapes, L, cf_n_heads, dt)
        attn_out = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous(), attn_mask=mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bb, L, d)
        h = h + F.linear(attn_out, cf_wo.to(dt)) * cf_gate.to(dt)

        of = h.float()
        out = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + out_eps) * out_norm_w.float()).to(dt)
        return out, new_shapes, w_pool

    runner = _compile_with_tpu_fallback(_proj_body, f"projector_L{L}")
    _TPU_LAYER_FN_CACHE[key] = runner
    return runner


def _vit_layer_body(
    hidden: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    ln1_w: torch.Tensor,
    ln1_b: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    bq: torch.Tensor,
    bk: torch.Tensor,
    bv: torch.Tensor,
    wo: torch.Tensor,
    bo: torch.Tensor,
    ln2_w: torch.Tensor,
    ln2_b: torch.Tensor,
    fc1_w: torch.Tensor,
    fc1_b: torch.Tensor,
    fc2_w: torch.Tensor,
    fc2_b: torch.Tensor,
    H: int,
    hd: int,
    eps: float,
) -> torch.Tensor:
    b, n, D = hidden.shape
    dt = hidden.dtype
    h = _ln(hidden, ln1_w, ln1_b, eps)
    w_qkv = torch.cat([wq.to(dt), wk.to(dt), wv.to(dt)], dim=0)
    b_qkv = torch.cat([bq.to(dt), bk.to(dt), bv.to(dt)], dim=0)
    qkv = F.linear(h, w_qkv, b_qkv)
    q, k, v = qkv.view(b, n, 3, H, hd).permute(2, 0, 3, 1, 4).unbind(0)
    a = F.scaled_dot_product_attention(
        q.contiguous(), k.contiguous(), v.contiguous(), attn_mask=attn_mask
    )
    a_flat = a.transpose(1, 2).contiguous().view(b, n, D)
    h_mid = hidden + F.linear(a_flat, wo.to(dt), bo.to(dt))
    h2 = _ln(h_mid, ln2_w, ln2_b, eps)
    mlp_out = F.linear(
        F.gelu(F.linear(h2, fc1_w.to(dt), fc1_b.to(dt)), approximate="tanh"),
        fc2_w.to(dt),
        fc2_b.to(dt),
    )
    return h_mid + mlp_out


def _get_tpu_vit_layer_fn(H: int, hd: int, eps: float):
    key = ("vit", H, hd, eps)
    fn = _TPU_LAYER_FN_CACHE.get(key)
    if fn is not None:
        return fn

    def _body(
        hidden, attn_mask,
        ln1_w, ln1_b, wq, wk, wv, bq, bk, bv, wo, bo,
        ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b,
    ):
        return _vit_layer_body(
            hidden, attn_mask,
            ln1_w, ln1_b, wq, wk, wv, bq, bk, bv, wo, bo,
            ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b,
            H, hd, eps,
        )

    def _ckpt_layer(
        hidden, attn_mask,
        ln1_w, ln1_b, wq, wk, wv, bq, bk, bv, wo, bo,
        ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b,
    ):
        if os.environ.get("HAYAI_TPU_AC", "1") == "1":
            return torch.utils.checkpoint.checkpoint(
                _body,
                hidden, attn_mask,
                ln1_w, ln1_b, wq, wk, wv, bq, bk, bv, wo, bo,
                ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b,
                use_reentrant=False,
            )
        return _body(
            hidden, attn_mask,
            ln1_w, ln1_b, wq, wk, wv, bq, bk, bv, wo, bo,
            ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b,
        )

    runner = _compile_with_tpu_fallback(_ckpt_layer, "vit_layer")
    _TPU_LAYER_FN_CACHE[key] = runner
    return runner


def _get_tpu_depth_fusion_fn(n_enc: int, eps: float, out_dt: torch.dtype):
    key = ("depth_fusion_3d", n_enc, eps, out_dt)
    fn = _TPU_LAYER_FN_CACHE.get(key)
    if fn is not None:
        return fn

    def _body(w_pool, wo_w, depth_logits, gamma, *states_and_norms):
        states = states_and_norms[:n_enc]
        norm_ws = states_and_norms[n_enc:]
        dt = states[0].dtype
        pooled = torch.stack([torch.bmm(w_pool, s) for s in states], dim=0)
        norm_w = torch.stack(norm_ws, dim=0).float()[:, None, None, :]
        pf = pooled.float()
        normed = (pf * torch.rsqrt(pf.pow(2).mean(-1, keepdim=True) + eps) * norm_w).to(dt)
        P_stack = F.linear(normed, wo_w.to(dt))
        alpha = depth_logits.float().softmax(dim=-1).to(P_stack.dtype)
        mixed = torch.einsum("jl,lbnd->jbnd", alpha, P_stack)
        return (mixed * gamma[:, None, None, :].to(mixed.dtype)).to(out_dt)

    def _ckpt_df(w_pool, wo_w, depth_logits, gamma, *states_and_norms):
        if os.environ.get("HAYAI_TPU_AC", "1") == "1":
            return torch.utils.checkpoint.checkpoint(
                _body, w_pool, wo_w, depth_logits, gamma, *states_and_norms,
                use_reentrant=False,
            )
        return _body(w_pool, wo_w, depth_logits, gamma, *states_and_norms)

    runner = _compile_with_tpu_fallback(_ckpt_df, "depth_fusion")
    _TPU_LAYER_FN_CACHE[key] = runner
    return runner


def _dec_unified_body(
    x: torch.Tensor,
    full_mask: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    d_res: torch.Tensor,
    attn_norm_w: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    w_o: torch.Tensor,
    attn_res_scale: torch.Tensor,
    ffn_norm_w: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    ffn_res_scale: torch.Tensor,
    h_q: int,
    h_kv: int,
    d_head: int,
    eps_attn: float,
    eps_ffn: float,
) -> torch.Tensor:
    b, s, _ = x.shape
    g = h_q // h_kv
    q_dim = h_q * d_head
    kv_dim = h_kv * d_head

    x = x + d_res.to(x.dtype)
    dt = x.dtype
    xf = x.float()
    x_norm = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps_attn) * attn_norm_w.float()).to(dt)

    w_qkv = torch.cat([w_q.to(dt), w_k.to(dt), w_v.to(dt)], dim=0)
    qkv = F.linear(x_norm, w_qkv)
    q_raw = qkv[..., :q_dim].view(b, s, h_q, d_head)
    k_raw = qkv[..., q_dim:q_dim + kv_dim].view(b, s, h_kv, d_head)
    v_t = qkv[..., q_dim + kv_dim:].view(b, s, h_kv, d_head).transpose(1, 2).contiguous()

    qf = (q_raw.float() * torch.rsqrt(q_raw.float().pow(2).mean(-1, keepdim=True) + eps_attn)) * q_norm_w.float()
    kf = (k_raw.float() * torch.rsqrt(k_raw.float().pow(2).mean(-1, keepdim=True) + eps_attn)) * k_norm_w.float()
    c = cos.unsqueeze(2).float()
    sn = sin.unsqueeze(2).float()
    q1, q2 = qf.unflatten(-1, (-1, 2)).unbind(-1)
    q = torch.stack((q1 * c - q2 * sn, q1 * sn + q2 * c), dim=-1).flatten(-2).to(dt)
    k1, k2 = kf.unflatten(-1, (-1, 2)).unbind(-1)
    k_t = torch.stack((k1 * c - k2 * sn, k1 * sn + k2 * c), dim=-1).flatten(-2).to(dt).transpose(1, 2).contiguous()
    q_g = q.view(b, s, h_kv, g, d_head).permute(0, 2, 1, 3, 4).reshape(b, h_kv, s * g, d_head).contiguous()

    out_attn = F.scaled_dot_product_attention(q_g, k_t, v_t, attn_mask=full_mask)
    o_flat = out_attn.view(b, h_kv, s, g, d_head).permute(0, 2, 1, 3, 4).reshape(b, s, q_dim)
    attn_out = F.linear(o_flat, w_o.to(dt))

    x_mid = x + attn_out * attn_res_scale.to(attn_out.dtype)
    xm_f = x_mid.float()
    ffn_in = (xm_f * torch.rsqrt(xm_f.pow(2).mean(-1, keepdim=True) + eps_ffn) * ffn_norm_w.float()).to(dt)
    w_gu = torch.cat([w_gate.to(dt), w_up.to(dt)], dim=0)
    gate, up = F.linear(ffn_in, w_gu).chunk(2, dim=-1)
    ffn_out = F.linear(F.silu(gate) * up, w_down.to(dt))
    return x_mid + ffn_out * ffn_res_scale.to(ffn_out.dtype)


def _get_tpu_dec_layer_fn(h_q: int, h_kv: int, d_head: int, eps_attn: float, eps_ffn: float):
    key = ("dec", h_q, h_kv, d_head, eps_attn, eps_ffn)
    fn = _TPU_LAYER_FN_CACHE.get(key)
    if fn is not None:
        return fn

    def _body(
        x, full_mask, cos, sin, d_res,
        attn_norm_w, w_q, w_k, w_v, q_norm_w, k_norm_w, w_o, attn_res_scale,
        ffn_norm_w, w_gate, w_up, w_down, ffn_res_scale,
    ):
        return _dec_unified_body(
            x, full_mask, cos, sin, d_res,
            attn_norm_w, w_q, w_k, w_v, q_norm_w, k_norm_w, w_o, attn_res_scale,
            ffn_norm_w, w_gate, w_up, w_down, ffn_res_scale,
            h_q, h_kv, d_head, eps_attn, eps_ffn,
        )

    def _ckpt_layer(
        x, full_mask, cos, sin, d_res,
        attn_norm_w, w_q, w_k, w_v, q_norm_w, k_norm_w, w_o, attn_res_scale,
        ffn_norm_w, w_gate, w_up, w_down, ffn_res_scale,
    ):
        if os.environ.get("HAYAI_TPU_AC", "1") == "1":
            return torch.utils.checkpoint.checkpoint(
                _body,
                x, full_mask, cos, sin, d_res,
                attn_norm_w, w_q, w_k, w_v, q_norm_w, k_norm_w, w_o, attn_res_scale,
                ffn_norm_w, w_gate, w_up, w_down, ffn_res_scale,
                use_reentrant=False,
            )
        return _body(
            x, full_mask, cos, sin, d_res,
            attn_norm_w, w_q, w_k, w_v, q_norm_w, k_norm_w, w_o, attn_res_scale,
            ffn_norm_w, w_gate, w_up, w_down, ffn_res_scale,
        )

    runner = _compile_with_tpu_fallback(_ckpt_layer, "dec_layer")
    _TPU_LAYER_FN_CACHE[key] = runner
    return runner


def _dec_last_unified_body(
    x: torch.Tensor,
    txt_mask: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    d_res: torch.Tensor,
    attn_norm_w: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    w_o: torch.Tensor,
    attn_res_scale: torch.Tensor,
    ffn_norm_w: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    ffn_res_scale: torch.Tensor,
    m_vision: int,
    h_q: int,
    h_kv: int,
    d_head: int,
    eps_attn: float,
    eps_ffn: float,
) -> torch.Tensor:
    b, s, _ = x.shape
    n_text = s - m_vision
    g = h_q // h_kv
    q_dim = h_q * d_head
    kv_dim = h_kv * d_head

    x = x + d_res.to(x.dtype)
    x_txt = x[:, m_vision:].contiguous()

    dt = x.dtype
    xf = x.float()
    x_norm = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps_attn) * attn_norm_w.float()).to(dt)

    q_raw = F.linear(x_norm[:, m_vision:], w_q.to(dt)).view(b, n_text, h_q, d_head)
    w_kv = torch.cat([w_k.to(dt), w_v.to(dt)], dim=0)
    kv_raw = F.linear(x_norm, w_kv)
    k_raw = kv_raw[..., :kv_dim].view(b, s, h_kv, d_head)
    v_t = kv_raw[..., kv_dim:].view(b, s, h_kv, d_head).transpose(1, 2).contiguous()

    qf = (q_raw.float() * torch.rsqrt(q_raw.float().pow(2).mean(-1, keepdim=True) + eps_attn)) * q_norm_w.float()
    cq = cos[:, m_vision:].unsqueeze(2).float()
    sq = sin[:, m_vision:].unsqueeze(2).float()
    q1, q2 = qf.unflatten(-1, (-1, 2)).unbind(-1)
    q_txt = torch.stack((q1 * cq - q2 * sq, q1 * sq + q2 * cq), dim=-1).flatten(-2).to(dt)

    kf = (k_raw.float() * torch.rsqrt(k_raw.float().pow(2).mean(-1, keepdim=True) + eps_attn)) * k_norm_w.float()
    ck = cos.unsqueeze(2).float()
    sk = sin.unsqueeze(2).float()
    k1, k2 = kf.unflatten(-1, (-1, 2)).unbind(-1)
    k_t = torch.stack((k1 * ck - k2 * sk, k1 * sk + k2 * ck), dim=-1).flatten(-2).to(dt).transpose(1, 2).contiguous()
    q_txt_g = q_txt.view(b, n_text, h_kv, g, d_head).permute(0, 2, 1, 3, 4).reshape(b, h_kv, n_text * g, d_head).contiguous()

    out_txt = F.scaled_dot_product_attention(q_txt_g, k_t, v_t, attn_mask=txt_mask)
    o_txt = out_txt.view(b, h_kv, n_text, g, d_head).permute(0, 2, 1, 3, 4).reshape(b, n_text, q_dim)
    attn_out = F.linear(o_txt, w_o.to(dt))

    x_mid = x_txt + attn_out * attn_res_scale.to(attn_out.dtype)
    xm_f = x_mid.float()
    ffn_in = (xm_f * torch.rsqrt(xm_f.pow(2).mean(-1, keepdim=True) + eps_ffn) * ffn_norm_w.float()).to(dt)
    w_gu = torch.cat([w_gate.to(dt), w_up.to(dt)], dim=0)
    gate, up = F.linear(ffn_in, w_gu).chunk(2, dim=-1)
    ffn_out = F.linear(F.silu(gate) * up, w_down.to(dt))
    return x_mid + ffn_out * ffn_res_scale.to(ffn_out.dtype)


def _get_tpu_dec_last_fn(m_vision: int, h_q: int, h_kv: int, d_head: int, eps_attn: float, eps_ffn: float):
    key = ("dec_last", m_vision, h_q, h_kv, d_head, eps_attn, eps_ffn)
    fn = _TPU_LAYER_FN_CACHE.get(key)
    if fn is not None:
        return fn

    def _body(
        x, txt_mask, cos, sin, d_res,
        attn_norm_w, w_q, w_k, w_v, q_norm_w, k_norm_w, w_o, attn_res_scale,
        ffn_norm_w, w_gate, w_up, w_down, ffn_res_scale,
    ):
        return _dec_last_unified_body(
            x, txt_mask, cos, sin, d_res,
            attn_norm_w, w_q, w_k, w_v, q_norm_w, k_norm_w, w_o, attn_res_scale,
            ffn_norm_w, w_gate, w_up, w_down, ffn_res_scale,
            m_vision, h_q, h_kv, d_head, eps_attn, eps_ffn,
        )

    def _ckpt_last(
        x, txt_mask, cos, sin, d_res,
        attn_norm_w, w_q, w_k, w_v, q_norm_w, k_norm_w, w_o, attn_res_scale,
        ffn_norm_w, w_gate, w_up, w_down, ffn_res_scale,
    ):
        if os.environ.get("HAYAI_TPU_AC", "1") == "1":
            return torch.utils.checkpoint.checkpoint(
                _body,
                x, txt_mask, cos, sin, d_res,
                attn_norm_w, w_q, w_k, w_v, q_norm_w, k_norm_w, w_o, attn_res_scale,
                ffn_norm_w, w_gate, w_up, w_down, ffn_res_scale,
                use_reentrant=False,
            )
        return _body(
            x, txt_mask, cos, sin, d_res,
            attn_norm_w, w_q, w_k, w_v, q_norm_w, k_norm_w, w_o, attn_res_scale,
            ffn_norm_w, w_gate, w_up, w_down, ffn_res_scale,
        )

    runner = _compile_with_tpu_fallback(_ckpt_last, f"dec_last_m{m_vision}")
    _TPU_LAYER_FN_CACHE[key] = runner
    return runner


def _get_tpu_loss_head_fn(final_eps: float, ids_eps: float, label_smoothing: float):
    key = ("loss_head_chunked", final_eps, ids_eps, float(label_smoothing))
    fn = _TPU_LAYER_FN_CACHE.get(key)
    if fn is not None:
        return fn

    def _loss_head(text_hidden, final_norm_w, output_head_w, ocr_labels, ids_hidden, ids_norm_w, ids_head_w):
        tf = text_hidden.float()
        normed = (tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + final_eps) * final_norm_w.float()).to(text_hidden.dtype)
        w_out = output_head_w.to(normed.dtype)
        valid_mask = ocr_labels != -100
        safe_y = ocr_labels.clamp_min(0)

        n_chunks = 4 if normed.shape[0] >= 4 and normed.shape[0] % 4 == 0 else 1
        normed_chunks = normed.chunk(n_chunks, dim=0)
        y_chunks = safe_y.chunk(n_chunks, dim=0)
        v_chunks = valid_mask.chunk(n_chunks, dim=0)

        loss_sum = torch.zeros((), dtype=torch.float32, device=text_hidden.device)
        for nc, yc, vc in zip(normed_chunks, y_chunks, v_chunks):
            logits_c = F.linear(nc.contiguous(), w_out).float()
            log_probs_c = F.log_softmax(logits_c, dim=-1)
            nll_c = -log_probs_c.gather(-1, yc.unsqueeze(-1)).squeeze(-1)
            smooth_c = -log_probs_c.mean(dim=-1)
            tok_c = (1.0 - label_smoothing) * nll_c + label_smoothing * smooth_c
            loss_sum = loss_sum + (tok_c * vc.float()).sum()

        denom = valid_mask.float().sum().clamp_min(1.0)
        ocr_loss = loss_sum / denom

        if_f = ids_hidden.float()
        ids_normed = (if_f * torch.rsqrt(if_f.pow(2).mean(-1, keepdim=True) + ids_eps) * ids_norm_w.float()).to(ids_hidden.dtype)
        ids_logits = F.linear(ids_normed, ids_head_w.to(ids_normed.dtype))
        return ocr_loss, ids_logits

    runner = _compile_with_tpu_fallback(_loss_head, "loss_head")
    _TPU_LAYER_FN_CACHE[key] = runner
    return runner


def _ce_chunk_sum(h_chunk: torch.Tensor, w_head: torch.Tensor, y_chunk: torch.Tensor, label_smoothing: float) -> torch.Tensor:
    w_cast = w_head.to(h_chunk.dtype) if w_head.dtype != h_chunk.dtype else w_head
    logits = F.linear(h_chunk, w_cast)
    return F.cross_entropy(logits.float(), y_chunk, label_smoothing=label_smoothing, reduction="sum")


@_maybe_compile
def _compiled_ce_sum(h_chunk: torch.Tensor, w_head: torch.Tensor, y_chunk: torch.Tensor, label_smoothing: float) -> torch.Tensor:
    w_cast = w_head.to(h_chunk.dtype) if w_head.dtype != h_chunk.dtype else w_head
    logits = F.linear(h_chunk, w_cast)
    return F.cross_entropy(logits.float(), y_chunk, label_smoothing=label_smoothing, reduction="sum")


def _chunked_linear_ce_loss(
    hidden: torch.Tensor,
    head_weight: torch.Tensor,
    labels: torch.Tensor,
    label_smoothing: float = 0.01,
    chunk_size: int = 2048,
) -> torch.Tensor:
    n_tok = labels.numel()
    if n_tok == 0:
        return hidden.sum() * 0.0
    if (not torch.is_grad_enabled()) or _IS_TPU or n_tok <= chunk_size:
        return _compiled_ce_sum(hidden, head_weight, labels, float(label_smoothing)) / float(n_tok)
    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, n_tok, chunk_size):
        end = min(start + chunk_size, n_tok)
        total = total + torch.utils.checkpoint.checkpoint(
            _ce_chunk_sum,
            hidden[start:end],
            head_weight,
            labels[start:end],
            label_smoothing,
            use_reentrant=False,
            preserve_rng_state=False,
        )
    return total / float(n_tok)


def _masked_ce_chunk_sum(
    h_chunk: torch.Tensor,
    w_head: torch.Tensor,
    y_chunk: torch.Tensor,
    valid_chunk: torch.Tensor,
    label_smoothing: float,
) -> torch.Tensor:
    w_cast = w_head.to(h_chunk.dtype) if w_head.dtype != h_chunk.dtype else w_head
    logits = F.linear(h_chunk, w_cast).float()
    log_probs = F.log_softmax(logits, dim=-1)
    safe_y = y_chunk.clamp_min(0)
    nll = -log_probs.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
    smooth = -log_probs.mean(dim=-1)
    tok_loss = (1.0 - label_smoothing) * nll + label_smoothing * smooth
    return (tok_loss * valid_chunk.float()).sum()


def _chunked_masked_ce_loss(
    hidden: torch.Tensor,
    head_weight: torch.Tensor,
    labels: torch.Tensor,
    label_smoothing: float = 0.01,
    chunk_size: int = 2048,
) -> torch.Tensor:
    n_tok = labels.numel()
    if n_tok == 0:
        return hidden.sum() * 0.0
    valid_flat = labels != -100
    denom = valid_flat.float().sum().clamp_min(1.0)
    return _masked_ce_chunk_sum(hidden, head_weight, labels, valid_flat, label_smoothing) / denom


def _norm_rope(x, w, cos, sin, out_dtype, eps=1e-6):
    xf = _rms(x.float(), None, eps) * w
    x1, x2 = xf.unflatten(-1, (-1, 2)).unbind(-1)
    c, s = cos.unsqueeze(2), sin.unsqueeze(2)
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2).to(out_dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _compiled_rmsnorm(x, self.weight, self.eps)


class VisualCausalFlow(nn.Module):
    def __init__(self, d_model: int = 512, n_heads: int = 8):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm = RMSNorm(d_model)
        self.wqkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.flow_gate = nn.Parameter(torch.zeros(d_model))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.ones_(self.norm.weight)
        nn.init.normal_(self.wqkv.weight, mean=0.0, std=self.d_model ** -0.5)
        nn.init.normal_(self.wo.weight, mean=0.0, std=self.d_model ** -0.5)
        nn.init.zeros_(self.flow_gate)

    @staticmethod
    def build_dual_causal_mask(new_shapes: torch.Tensor, L: int, n_heads: int, dtype: torch.dtype) -> torch.Tensor:
        dev = new_shapes.device
        b = new_shapes.shape[0]
        ho = new_shapes[:, 0:1].clamp(min=1)
        wo = new_shapes[:, 1:2].clamp(min=1)
        lens = ho * wo

        p = torch.arange(L, device=dev, dtype=torch.long)[None, :]
        valid = p < lens
        horiz_causal = (p[:, :, None] >= p[:, None, :]) & valid[:, None, :]

        oy = p // wo
        ox = p % wo
        vert_rank = (wo - 1 - ox).clamp(min=0) * ho + oy
        vert_causal = (vert_rank[:, :, None] >= vert_rank[:, None, :]) & valid[:, None, :]

        p0_mask = (torch.arange(L, device=dev, dtype=torch.long) == 0)[None, None, :]
        horiz_causal = horiz_causal | ((~valid[:, :, None]) & p0_mask)
        vert_causal = vert_causal | ((~valid[:, :, None]) & p0_mask)

        h_half = n_heads // 2
        dual_bool = torch.cat(
            [
                horiz_causal.unsqueeze(1).expand(b, h_half, L, L),
                vert_causal.unsqueeze(1).expand(b, n_heads - h_half, L, L),
            ],
            dim=1,
        )
        zero_dt = torch.zeros((), dtype=dtype, device=dev)
        neginf_dt = torch.full((), float("-inf"), dtype=dtype, device=dev)
        return torch.where(dual_bool, zero_dt, neginf_dt)

    def forward(self, x: torch.Tensor, new_shapes: torch.Tensor) -> torch.Tensor:
        b, L, d = x.shape
        dt = x.dtype
        h = self.norm(x)
        wqkv = self.wqkv.weight.to(dt) if self.wqkv.weight.dtype != dt else self.wqkv.weight
        wo = self.wo.weight.to(dt) if self.wo.weight.dtype != dt else self.wo.weight
        qkv = F.linear(h, wqkv)
        q, k, v = _vision_qkv_split(qkv, self.n_heads, self.d_head)
        mask = self.build_dual_causal_mask(new_shapes, L, self.n_heads, q.dtype)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, L, d)
        return x + F.linear(attn_out, wo) * self.flow_gate.to(dt)


class DSCProjector(nn.Module):
    def __init__(self, d_vision: int = 768, d_model: int = 512, downscale_factor: int = 2):
        super().__init__()
        self.d_vision = d_vision
        self.d_model = d_model
        self.downscale = downscale_factor
        unshuffle_dim = d_vision * (downscale_factor ** 2)

        self.norm = nn.LayerNorm(unshuffle_dim)
        self.mlp = nn.Sequential(
            nn.Linear(unshuffle_dim, d_model, bias=False),
            nn.GELU(),
            nn.Linear(d_model, d_model, bias=False),
        )
        self.dw_weight = nn.Parameter(torch.zeros(9, d_model))
        self.dw_bias = nn.Parameter(torch.zeros(d_model))
        self.causal_flow = VisualCausalFlow(d_model=d_model, n_heads=8)
        self.out_norm = RMSNorm(d_model)

    def reset_dw_parameters(self):
        nn.init.zeros_(self.dw_weight)
        nn.init.zeros_(self.dw_bias)
        self.causal_flow.reset_parameters()

    @staticmethod
    def gather_patches(
        flat: torch.Tensor,
        base: torch.Tensor,
        spatial_shapes: torch.Tensor,
        bucket: int = 1,
        ss_list: Optional[List[Tuple[int, int]]] = None,
        fixed_L: Optional[int] = None,
    ):
        dev = flat.device
        if fixed_L is not None:
            L = fixed_L
            lens_list = None
        else:
            if ss_list is not None:
                lens_list = [((h + 1) // 2) * ((w + 1) // 2) for h, w in ss_list]
                L = max(lens_list) if lens_list else 1
            else:
                ss_cpu = (
                    spatial_shapes
                    if spatial_shapes.device.type == "cpu"
                    else spatial_shapes.detach().to("cpu", torch.long)
                )
                ho_c, wo_c = (ss_cpu[:, 0] + 1) // 2, (ss_cpu[:, 1] + 1) // 2
                lens_list = (ho_c * wo_c).tolist()
                L = int(max(lens_list)) if lens_list else 1
            L = max(1, -(-L // bucket) * bucket)

        ss_gpu = spatial_shapes.long() if spatial_shapes.device == dev else spatial_shapes.to(dev, dtype=torch.long, non_blocking=True)
        h, w = ss_gpu[:, 0], ss_gpu[:, 1]
        ho, wo = (h + 1) // 2, (w + 1) // 2
        lens = ho * wo

        tokens_3072, idx00, idx01, idx10, idx11 = _unshuffle_2x2_gather(flat, base, h, w, ho, wo, L)
        new_shapes = torch.stack([ho, wo], dim=1)
        return tokens_3072, new_shapes, lens, lens_list, L, (idx00, idx01, idx10, idx11)

    def forward(
        self,
        visual_features: torch.Tensor,
        spatial_shapes: torch.Tensor,
        ss_list: Optional[List[Tuple[int, int]]] = None,
        return_patch_indices: bool = False,
        m_vision: Optional[int] = None,
    ):
        if isinstance(visual_features, (list, tuple)):
            visual_features = visual_features[-1]
        if _IS_TPU and self.training and torch.is_grad_enabled() and m_vision is not None:
            cf = self.causal_flow
            proj_fn = _get_tpu_projector_fn(
                m_vision, self.norm.eps, self.out_norm.eps, cf.n_heads, cf.d_head, cf.norm.eps
            )
            out, new_shapes, w_pool = proj_fn(
                visual_features, spatial_shapes,
                self.norm.weight, self.norm.bias, self.mlp[0].weight, self.mlp[2].weight,
                self.dw_weight, self.dw_bias,
                cf.norm.weight, cf.wqkv.weight, cf.wo.weight, cf.flow_gate,
                self.out_norm.weight,
            )
            if return_patch_indices:
                return out, new_shapes, None, w_pool
            return out, new_shapes
        bb, mm, _ = visual_features.shape
        dev = visual_features.device
        base = torch.arange(bb, device=dev, dtype=torch.long) * mm
        bucket = 8 if self.training else 1

        tokens_3072, new_shapes, _, lens_list, L, patch_idx = self.gather_patches(
            visual_features.reshape(bb * mm, -1), base, spatial_shapes, bucket=bucket, ss_list=ss_list, fixed_L=m_vision
        )
        if (not _IS_TPU) and self.training and torch.is_grad_enabled() and os.environ.get("HAYAI_COMPILE_BLOCKS", "1") == "1":
            cf = self.causal_flow
            out = _dsc_projector_body_compiled(
                tokens_3072,
                new_shapes,
                self.norm.weight,
                self.norm.bias,
                self.norm.eps,
                self.mlp[0].weight,
                self.mlp[2].weight,
                self.dw_weight,
                self.dw_bias,
                cf.norm.weight,
                cf.norm.eps,
                cf.wqkv.weight,
                cf.wo.weight,
                cf.flow_gate,
                cf.n_heads,
                cf.d_head,
                self.out_norm.weight,
                self.out_norm.eps,
            )
        else:
            dt = tokens_3072.dtype
            h = _ln(tokens_3072, self.norm.weight, self.norm.bias, self.norm.eps)
            h = F.gelu(F.linear(h, self.mlp[0].weight.to(dt)))
            h = F.linear(h, self.mlp[2].weight.to(dt))

            base_comp = torch.arange(bb, device=dev, dtype=torch.long) * L
            h = _dw_gather_mix_compiled(
                h.reshape(bb * L, -1), base_comp, new_shapes[:, 0], new_shapes[:, 1], L, self.dw_weight, self.dw_bias
            )
            h = self.causal_flow(h, new_shapes)
            out = _compiled_rmsnorm(h, self.out_norm.weight, self.out_norm.eps)

        if return_patch_indices:
            return out, new_shapes, lens_list, patch_idx
        return out, new_shapes


class StaticDepthFusion(nn.Module):
    def __init__(self, d_vision: int = 768, d_model: int = 512,
                 n_decoder_layers: int = 12, n_encoder_depths: int = 12):
        super().__init__()
        self.d_vision = d_vision
        self.d_model = d_model
        self.n_decoder_layers = n_decoder_layers
        self.n_encoder_depths = n_encoder_depths

        self.norms = nn.ModuleList([RMSNorm(d_vision) for _ in range(n_encoder_depths)])
        self.wo = nn.Linear(d_vision, d_model, bias=False)
        self.gamma = nn.Parameter(torch.zeros(n_decoder_layers, d_model))
        self.depth_logits = nn.Parameter(torch.zeros(n_decoder_layers, n_encoder_depths))
        self.reset_parameters()

    def reset_parameters(self):
        for norm in self.norms:
            nn.init.ones_(norm.weight)
        nn.init.normal_(self.wo.weight, mean=0.0, std=self.d_vision ** -0.5)
        nn.init.zeros_(self.gamma)
        nn.init.zeros_(self.depth_logits)

    def forward(
        self,
        enc_states: list,
        target_len: Optional[int] = None,
        out_dtype: Optional[torch.dtype] = None,
        patch_indices: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        states = enc_states[:self.n_encoder_depths]
        n_enc = len(states)
        b, mm, d = states[0].shape
        dt = states[0].dtype
        out_dt = out_dtype if out_dtype is not None else dt
        w = self.wo.weight.to(dt) if self.wo.weight.dtype != dt else self.wo.weight
        L = target_len if target_len is not None else mm
        eps = self.norms[0].eps if n_enc > 0 else 1e-6

        if patch_indices is not None:
            if isinstance(patch_indices, torch.Tensor):
                w_pool = patch_indices
                if _IS_TPU and self.training and torch.is_grad_enabled() and os.environ.get("HAYAI_TPU_PER_LAYER", "1") == "1":
                    df_fn = _get_tpu_depth_fusion_fn(n_enc, eps, out_dt)
                    norm_ws = [n.weight for n in self.norms[:n_enc]]
                    return df_fn(
                        w_pool, self.wo.weight, self.depth_logits, self.gamma,
                        *states, *norm_ws,
                    )
                pooled = torch.stack([torch.bmm(w_pool, s) for s in states], dim=0)
            else:
                idx00, idx01, idx10, idx11 = patch_indices
                norm_w_stack = torch.stack([n.weight for n in self.norms[:n_enc]], dim=0)
                if (not _IS_TPU) and self.training and torch.is_grad_enabled() and os.environ.get("HAYAI_COMPILE_BLOCKS", "1") == "1":
                    return _depth_fusion_compiled(
                        idx00, idx01, idx10, idx11, eps,
                        self.wo.weight, self.depth_logits, self.gamma, out_dt, norm_w_stack, *states
                    )
                s_flat = torch.stack(states, dim=2).reshape(b * mm, n_enc * d)
                pooled = (
                    s_flat.index_select(0, idx00)
                    + s_flat.index_select(0, idx01)
                    + s_flat.index_select(0, idx10)
                    + s_flat.index_select(0, idx11)
                ) * 0.25
                pooled = pooled.view(b, L, n_enc, d).permute(2, 0, 1, 3)
            norm_w = torch.stack([n.weight for n in self.norms[:n_enc]], dim=0).float()[:, None, None, :]
            pf = pooled.float()
            normed = (pf * torch.rsqrt(pf.pow(2).mean(-1, keepdim=True) + eps) * norm_w).to(dt)
            P_stack = F.linear(normed, w)
            return _depth_mix_gamma(P_stack, self.depth_logits, self.gamma, out_dt)

        normed = []
        for norm, s in zip(self.norms, states):
            if target_len is not None and s.size(1) != target_len:
                s = s[:, :target_len] if s.size(1) > target_len else F.pad(s, (0, 0, 0, target_len - s.size(1)))
            normed.append(_compiled_rmsnorm(s, norm.weight, norm.eps))

        P_stack = F.linear(torch.stack(normed, dim=0), w)
        del normed
        return _depth_mix_gamma(P_stack, self.depth_logits, self.gamma, out_dt)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ffn: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ffn, bias=False)
        self.w_up = nn.Linear(d_model, d_ffn, bias=False)
        self.w_down = nn.Linear(d_ffn, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_gu = _fused_cat2_cast(self.w_gate.weight, self.w_up.weight, x.dtype)
        gu = F.linear(x, w_gu)
        act = _swiglu_chunk_act(gu)
        return F.linear(act, self.w_down.weight.to(act.dtype))


class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model: int, h_q: int = 8, h_kv: int = 2, d_head: int = 64):
        super().__init__()
        self.h_q, self.h_kv, self.d_head = h_q, h_kv, d_head
        self.num_queries_per_kv = h_q // h_kv
        self.w_q = nn.Linear(d_model, h_q * d_head, bias=False)
        self.w_k = nn.Linear(d_model, h_kv * d_head, bias=False)
        self.w_v = nn.Linear(d_model, h_kv * d_head, bias=False)
        self.w_o = nn.Linear(h_q * d_head, d_model, bias=False)
        self.q_norm = RMSNorm(d_head)
        self.k_norm = RMSNorm(d_head)

    def forward(self, x, mask=None, cos_sin=None, kv_cache=None, layer_idx=None,
                cache_seqlens=0, q_offset: int = 0, m_vision: int = 0,
                vis_mask=None, txt_mask=None):
        b, s, _ = x.shape

        if kv_cache is None and cos_sin is not None and m_vision > 0:
            cos, sin = cos_sin
            g = self.num_queries_per_kv
            hkv = self.h_kv
            dh = self.d_head
            hq = self.h_q
            n_text = s - m_vision

            if q_offset == 0:
                w_qkv = _fused_cat3_cast(self.w_q.weight, self.w_k.weight, self.w_v.weight, x.dtype)
                qkv = F.linear(x, w_qkv)
                q, k_t, v_t = _fused_qkv_split_norm_rope(
                    qkv, self.q_norm.weight, self.k_norm.weight, cos, sin, hq, hkv, dh, self.q_norm.eps
                )
                q_vis = q[:, :m_vision].view(b, m_vision, hkv, g, dh).permute(0, 2, 1, 3, 4).reshape(b, hkv, m_vision * g, dh)
                out_vis = F.scaled_dot_product_attention(
                    q_vis, k_t[:, :, :m_vision], v_t[:, :, :m_vision], attn_mask=vis_mask
                )
                out_vis = out_vis.view(b, hkv, m_vision, g, dh).permute(0, 2, 1, 3, 4).reshape(b, m_vision, hq * dh)

                q_txt = q[:, m_vision:].view(b, n_text, hkv, g, dh).permute(0, 2, 1, 3, 4).reshape(b, hkv, n_text * g, dh)
                out_txt = F.scaled_dot_product_attention(
                    q_txt, k_t, v_t, attn_mask=txt_mask
                )
                out_txt = out_txt.view(b, hkv, n_text, g, dh).permute(0, 2, 1, 3, 4).reshape(b, n_text, hq * dh)

                ctx = torch.cat([out_vis, out_txt], dim=1)
                return self.w_o(ctx)
            else:
                q_raw = F.linear(x[:, q_offset:], self.w_q.weight.to(x.dtype))
                w_kv = _fused_cat2_cast(self.w_k.weight, self.w_v.weight, x.dtype)
                kv_raw = F.linear(x, w_kv)
                q_txt, k_t, v_t = _fused_kv_norm_rope(
                    q_raw, kv_raw, self.q_norm.weight, self.k_norm.weight,
                    cos, sin, q_offset, hq, hkv, dh, self.q_norm.eps
                )
                sq = q_txt.shape[1]
                q_txt_g = q_txt.view(b, sq, hkv, g, dh).permute(0, 2, 1, 3, 4).reshape(b, hkv, sq * g, dh)
                out_txt = F.scaled_dot_product_attention(
                    q_txt_g, k_t, v_t, attn_mask=txt_mask
                )
                out_txt = out_txt.view(b, hkv, sq, g, dh).permute(0, 2, 1, 3, 4).reshape(b, sq, hq * dh)
                return F.linear(out_txt, self.w_o.weight.to(out_txt.dtype))

        x_q = x[:, q_offset:] if q_offset > 0 else x
        sq = x_q.size(1)

        q = self.q_norm(F.linear(x_q, self.w_q.weight.to(x_q.dtype)).view(b, sq, self.h_q, self.d_head))
        k = self.k_norm(F.linear(x, self.w_k.weight.to(x.dtype)).view(b, s, self.h_kv, self.d_head))
        v = F.linear(x, self.w_v.weight.to(x.dtype)).view(b, s, self.h_kv, self.d_head)
        if cos_sin is not None:
            cos, sin = cos_sin
            q = apply_rotary_emb_2d(q, cos[:, q_offset:], sin[:, q_offset:]) if q_offset > 0 else apply_rotary_emb_2d(q, cos, sin)
            k = apply_rotary_emb_2d(k, cos, sin)
        k_t, v_t = k.transpose(1, 2), v.transpose(1, 2)
        if kv_cache is not None:
            kc, vc = kv_cache[layer_idx]
            kc[:, :, cache_seqlens:cache_seqlens + s] = k_t
            vc[:, :, cache_seqlens:cache_seqlens + s] = v_t
            k_t, v_t = kc[:, :, :cache_seqlens + s], vc[:, :, :cache_seqlens + s]
        eff_mask = mask[:, :, q_offset:, :] if (q_offset > 0 and mask is not None and mask.size(-2) == s) else mask
        ctx = _sdpa_gqa(q.transpose(1, 2), k_t, v_t, eff_mask)
        ctx_flat = ctx.transpose(1, 2).reshape(b, sq, -1)
        return F.linear(ctx_flat, self.w_o.weight.to(ctx_flat.dtype))


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, h_q: int, h_kv: int, d_ffn: int):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = GroupedQueryAttention(d_model, h_q, h_kv)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ffn)
        self.attn_res_scale = nn.Parameter(torch.ones(d_model))
        self.ffn_res_scale = nn.Parameter(torch.ones(d_model))

    def forward(self, x, mask=None, cos_sin=None, kv_cache=None, layer_idx=None,
                cache_seqlens=0, q_offset: int = 0, m_vision: int = 0,
                vis_mask=None, txt_mask=None, depth_res_layer: Optional[torch.Tensor] = None):
        if depth_res_layer is not None:
            x, x_norm = _fused_depth_res_rmsnorm(
                x, depth_res_layer, m_vision, self.attn_norm.weight, self.attn_norm.eps
            )
        else:
            x_norm = self.attn_norm(x)

        attn_out = self.attn(
            x_norm, mask=mask, cos_sin=cos_sin, kv_cache=kv_cache,
            layer_idx=layer_idx, cache_seqlens=cache_seqlens, q_offset=q_offset,
            m_vision=m_vision, vis_mask=vis_mask, txt_mask=txt_mask,
        )
        if q_offset > 0:
            x = x[:, q_offset:]
        x, ffn_in = _fused_res_add_rmsnorm(
            x, attn_out, self.attn_res_scale, self.ffn_norm.weight, self.ffn_norm.eps
        )
        ffn_out = self.ffn(ffn_in)
        return _fused_res_add_only(x, ffn_out, self.ffn_res_scale)


@lru_cache(maxsize=64)
def _base_block_mask(m_vision: int, n_text: int, device_str: str, inference: bool = False) -> torch.Tensor:
    dev = torch.device(device_str)
    total = m_vision + n_text
    allowed = torch.zeros((total, total), dtype=torch.bool, device=dev)
    allowed[:m_vision, :m_vision] = True
    allowed[m_vision:, :m_vision] = True
    allowed[m_vision:, m_vision:] = torch.tril(torch.ones((n_text, n_text), dtype=torch.bool, device=dev))
    return allowed


@lru_cache(maxsize=64)
def _base_txt_causal_mask_gqa(m_vision: int, n_text: int, g: int, device_str: str, inference: bool = False) -> torch.Tensor:
    dev = torch.device(device_str)
    total = m_vision + n_text
    allowed = torch.ones((n_text, total), dtype=torch.bool, device=dev)
    allowed[:, m_vision:] = torch.tril(torch.ones((n_text, n_text), dtype=torch.bool, device=dev))
    return allowed.repeat_interleave(g, dim=0)[None, None]


class VisualCausalOCRDecoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 512, d_vision: int = 768,
                 d_ffn: int = 2048, n_layers: int = 12, num_ids_classes: int = 226,
                 n_vision_layers: int = 12, downscale_factor: int = 2,
                 text_rope_offset: float = TEXT_ROPE_OFFSET):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.text_rope_offset = float(text_rope_offset)
        self.projector = DSCProjector(d_vision=d_vision, d_model=d_model, downscale_factor=downscale_factor)
        self.depth_fusion = StaticDepthFusion(
            d_vision=d_vision, d_model=d_model,
            n_decoder_layers=n_layers, n_encoder_depths=n_vision_layers
        )
        self.token_embeddings = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([DecoderLayer(d_model, 8, 2, d_ffn) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d_model)
        self.output_head = nn.Linear(d_model, vocab_size, bias=False)

        self.ids_norm = RMSNorm(d_model)
        self.ids_head = nn.Linear(d_model, num_ids_classes, bias=False)

    @staticmethod
    def generate_block_causal_mask(m_vision: int, n_text: int, device, vis_lens: torch.Tensor = None):
        base = _base_block_mask(m_vision, n_text, str(device), torch.is_inference_mode_enabled())[None, None]
        if vis_lens is None:
            return base
        pos = torch.arange(m_vision, device=device)[None]
        key_valid = torch.cat([
            pos < vis_lens[:, None],
            torch.ones((vis_lens.size(0), n_text), dtype=torch.bool, device=device)
        ], dim=1)
        return base & key_valid[:, None, None, :]

    @staticmethod
    def _build_split_gqa_masks(
        m_vision: int,
        n_text: int,
        g: int,
        device: torch.device,
        dtype: torch.dtype,
        vis_lens: torch.Tensor,
        has_vis_pad: bool,
        always_build_vis_mask: bool = False,
    ):
        zero_dt = torch.zeros((), dtype=dtype, device=device)
        neginf_dt = torch.full((), float("-inf"), dtype=dtype, device=device)

        if always_build_vis_mask or device.type == "tpu":
            vis_left = torch.ones((n_text, m_vision), dtype=torch.bool, device=device)
            txt_tril = torch.tril(torch.ones((n_text, n_text), dtype=torch.bool, device=device))
            base_txt_bool = torch.cat([vis_left, txt_tril], dim=1).repeat_interleave(g, dim=0)[None, None]
        else:
            base_txt_bool = _base_txt_causal_mask_gqa(
                m_vision, n_text, g, str(device), torch.is_inference_mode_enabled()
            )

        if not has_vis_pad and not always_build_vis_mask:
            vis_mask = None
            txt_mask = torch.where(base_txt_bool, zero_dt, neginf_dt)
            return vis_mask, txt_mask

        b = vis_lens.size(0)
        pos = torch.arange(m_vision, device=device)[None, :]
        vis_valid = pos < vis_lens[:, None]
        vis_mask = torch.where(vis_valid[:, None, None, :], zero_dt, neginf_dt).expand(b, 1, m_vision * g, m_vision)
        key_valid = torch.cat(
            [vis_valid, torch.ones((b, n_text), dtype=torch.bool, device=device)], dim=1
        )[:, None, None, :]
        txt_bool = base_txt_bool & key_valid
        txt_mask = torch.where(txt_bool, zero_dt, neginf_dt)
        return vis_mask, txt_mask

    @staticmethod
    def _build_unified_gqa_masks(
        m_vision: int,
        n_text: int,
        g: int,
        device: torch.device,
        dtype: torch.dtype,
        vis_lens: torch.Tensor,
    ):
        b = vis_lens.size(0)
        s = m_vision + n_text
        zero_dt = torch.zeros((), dtype=dtype, device=device)
        neginf_dt = torch.full((), float("-inf"), dtype=dtype, device=device)
        q_idx = torch.arange(s, device=device)[:, None]
        k_idx = torch.arange(s, device=device)[None, :]
        base = (k_idx < m_vision) | ((q_idx >= m_vision) & (k_idx <= q_idx))
        pos = torch.arange(m_vision, device=device)[None, :]
        vis_valid = pos < vis_lens[:, None]
        key_valid = torch.cat(
            [vis_valid, torch.ones((b, n_text), dtype=torch.bool, device=device)], dim=1
        )[:, None, None, :]
        full_bool = base[None, None, :, :] & key_valid
        full_mask = torch.where(full_bool.repeat_interleave(g, dim=-2), zero_dt, neginf_dt)
        txt_bool = full_bool[:, :, m_vision:, :]
        txt_mask = torch.where(txt_bool.repeat_interleave(g, dim=-2), zero_dt, neginf_dt)
        return full_mask, txt_mask

    def forward(self, visual_features: torch.Tensor, spatial_shapes: torch.Tensor,
                text_token_ids: torch.Tensor, return_ids: bool = False,
                valid_mask: Optional[torch.Tensor] = None,
                ids_mask: Optional[torch.Tensor] = None,
                ss_list: Optional[List[Tuple[int, int]]] = None,
                enc_states: Optional[list] = None,
                valid_idx: Optional[torch.Tensor] = None,
                ids_sub_idx: Optional[torch.Tensor] = None,
                ocr_labels: Optional[torch.Tensor] = None,
                label_smoothing: float = 0.01,
                m_vision: Optional[int] = None):
        if isinstance(visual_features, (list, tuple)):
            if enc_states is None:
                enc_states = visual_features[:-1]
            visual_features = visual_features[-1]

        vis, new_shapes, lens_list, patch_idx = self.projector(
            visual_features, spatial_shapes, ss_list=ss_list, return_patch_indices=True, m_vision=m_vision
        )
        m_vis = vis.size(1)
        n_text = text_token_ids.size(1)
        vis_lens = new_shapes[:, 0] * new_shapes[:, 1]
        has_vis_pad = True if lens_list is None else any(l < m_vis for l in lens_list)

        depth_res = None
        if enc_states is not None and self.depth_fusion is not None:
            depth_res = self.depth_fusion(
                enc_states, target_len=m_vis, out_dtype=vis.dtype, patch_indices=patch_idx
            )

        use_tpu_per_layer = (
            _IS_TPU
            and self.training
            and torch.is_grad_enabled()
            and os.environ.get("HAYAI_TPU_PER_LAYER", "1") == "1"
            and m_vis > 0
        )
        n_layers = len(self.layers)
        use_compiled_dec = (
            not use_tpu_per_layer
            and self.training
            and torch.is_grad_enabled()
            and os.environ.get("HAYAI_COMPILE_BLOCKS", "1") == "1"
            and m_vis > 0
        )
        if (not use_tpu_per_layer) and (not use_compiled_dec) and depth_res is not None:
            vis = vis + depth_res[0]

        txt_emb = self.token_embeddings(text_token_ids).to(vis.dtype)
        g = self.layers[0].attn.num_queries_per_kv
        cos_sin = compute_batch_2d_mrope_freqs(
            new_shapes, m_vis, n_text, d_head=64, device=vis.device,
            text_offset=self.text_rope_offset, dtype=vis.dtype
        )

        ids_hidden = None
        if use_tpu_per_layer:
            full_mask, txt_mask = self._build_unified_gqa_masks(
                m_vis, n_text, g, vis.device, vis.dtype, vis_lens
            )
            if depth_res is not None:
                depth_res_list = [F.pad(t, (0, 0, 0, n_text)) for t in depth_res.unbind(0)]
            else:
                zero_dr = torch.zeros((vis.size(0), m_vis + n_text, self.d_model), dtype=vis.dtype, device=vis.device)
                depth_res_list = [zero_dr] * n_layers
            cos, sin = cos_sin
            cos = cos.contiguous()
            sin = sin.contiguous()
            x = torch.cat([vis, txt_emb], dim=1)
            for idx, layer in enumerate(self.layers):
                at, ff = layer.attn, layer.ffn
                d_res = depth_res_list[idx]
                if idx < n_layers - 1:
                    dec_fn = _get_tpu_dec_layer_fn(at.h_q, at.h_kv, at.d_head, layer.attn_norm.eps, layer.ffn_norm.eps)
                    x = dec_fn(
                        x, full_mask, cos, sin, d_res,
                        layer.attn_norm.weight, at.w_q.weight, at.w_k.weight, at.w_v.weight,
                        at.q_norm.weight, at.k_norm.weight, at.w_o.weight, layer.attn_res_scale,
                        layer.ffn_norm.weight, ff.w_gate.weight, ff.w_up.weight, ff.w_down.weight,
                        layer.ffn_res_scale,
                    )
                    if idx == 5 and return_ids and self.ids_head is not None:
                        ids_hidden = x[:, m_vis:].clone()
                else:
                    dec_last_fn = _get_tpu_dec_last_fn(m_vis, at.h_q, at.h_kv, at.d_head, layer.attn_norm.eps, layer.ffn_norm.eps)
                    x = dec_last_fn(
                        x, txt_mask, cos, sin, d_res,
                        layer.attn_norm.weight, at.w_q.weight, at.w_k.weight, at.w_v.weight,
                        at.q_norm.weight, at.k_norm.weight, at.w_o.weight, layer.attn_res_scale,
                        layer.ffn_norm.weight, ff.w_gate.weight, ff.w_up.weight, ff.w_down.weight,
                        layer.ffn_res_scale,
                    )
                    if idx == 5 and return_ids and self.ids_head is not None:
                        ids_hidden = x
        elif use_compiled_dec and cos_sin is not None:
            vis_mask, txt_mask = _build_split_gqa_masks_compiled(
                vis_lens, vis, txt_emb, g, vis.dtype
            )
            depth_res_padded = F.pad(depth_res, (0, 0, 0, n_text)) if depth_res is not None else None
            cos, sin = cos_sin
            x = torch.cat([vis, txt_emb], dim=1)
            b = x.shape[0]
            for idx, layer in enumerate(self.layers):
                d_res = depth_res_padded[idx] if depth_res_padded is not None else None
                at, ff = layer.attn, layer.ffn
                hq, hkv, dh = at.h_q, at.h_kv, at.d_head
                if idx < n_layers - 1:
                    x, q_raw, k_raw, v_t = _dec_pre_attn_compiled(
                        x, d_res, hq, hkv, dh, layer.attn_norm.eps,
                        layer.attn_norm.weight, at.w_q.weight, at.w_k.weight, at.w_v.weight,
                    )
                    q_normed = _compiled_rmsnorm(q_raw, at.q_norm.weight, at.q_norm.eps)
                    k_normed = _compiled_rmsnorm(k_raw, at.k_norm.weight, at.k_norm.eps)
                    q, k_t = _apply_qk_rope_compiled(q_normed, k_normed, cos, sin)
                    q_vis = q[:, :m_vis].view(b, m_vis, hkv, g, dh).permute(0, 2, 1, 3, 4).reshape(b, hkv, m_vis * g, dh)
                    q_txt = q[:, m_vis:].view(b, n_text, hkv, g, dh).permute(0, 2, 1, 3, 4).reshape(b, hkv, n_text * g, dh)
                    out_vis = F.scaled_dot_product_attention(
                        q_vis, k_t[:, :, :m_vis], v_t[:, :, :m_vis], attn_mask=vis_mask
                    )
                    out_txt = F.scaled_dot_product_attention(q_txt, k_t, v_t, attn_mask=txt_mask)
                    o_vis = out_vis.view(b, hkv, m_vis, g, dh).permute(0, 2, 1, 3, 4).reshape(b, m_vis, hq * dh)
                    o_txt = out_txt.view(b, hkv, n_text, g, dh).permute(0, 2, 1, 3, 4).reshape(b, n_text, hq * dh)
                    attn_ctx = torch.cat([o_vis, o_txt], dim=1)
                    x = _dec_post_attn_ffn_compiled(
                        x, attn_ctx, layer.ffn_norm.eps,
                        at.w_o.weight, layer.attn_res_scale,
                        layer.ffn_norm.weight, ff.w_gate.weight, ff.w_up.weight, ff.w_down.weight,
                        layer.ffn_res_scale,
                    )
                    if idx == 5 and return_ids and self.ids_head is not None:
                        ids_hidden = x[:, m_vis:]
                else:
                    x, x_norm, k_normed, v_t = _dec_last_pre_attn_compiled(
                        x, d_res, hkv, dh, layer.attn_norm.eps,
                        layer.attn_norm.weight, at.w_k.weight, at.w_v.weight, at.k_norm.weight,
                    )
                    q_raw = F.linear(x_norm[:, m_vis:], at.w_q.weight.to(x_norm.dtype)).view(b, n_text, hq, dh)
                    q_normed = _compiled_rmsnorm(q_raw, at.q_norm.weight, layer.attn_norm.eps)
                    q_txt = apply_rotary_emb_2d(
                        q_normed, cos[:, m_vis:].contiguous(), sin[:, m_vis:].contiguous()
                    )
                    k_t = apply_rotary_emb_2d(k_normed, cos, sin).transpose(1, 2).contiguous()
                    q_txt_g = q_txt.view(b, n_text, hkv, g, dh).permute(0, 2, 1, 3, 4).reshape(b, hkv, n_text * g, dh)
                    out_txt = F.scaled_dot_product_attention(q_txt_g, k_t, v_t, attn_mask=txt_mask)
                    x = _dec_last_post_attn_ffn_compiled(
                        x[:, m_vis:], out_txt,
                        hq, hkv, dh, layer.ffn_norm.eps,
                        at.w_o.weight, layer.attn_res_scale,
                        layer.ffn_norm.weight, ff.w_gate.weight, ff.w_up.weight, ff.w_down.weight,
                        layer.ffn_res_scale,
                    )
                    if idx == 5 and return_ids and self.ids_head is not None:
                        ids_hidden = x
        else:
            vis_mask, txt_mask = self._build_split_gqa_masks(
                m_vis, n_text, g, vis.device, vis.dtype, vis_lens, has_vis_pad,
                always_build_vis_mask=self.training,
            )
            x = torch.cat([vis, txt_emb], dim=1)
            for idx, layer in enumerate(self.layers):
                d_res = depth_res[idx] if (idx > 0 and depth_res is not None) else None
                is_last = idx == n_layers - 1
                x = layer(
                    x, mask=None, cos_sin=cos_sin, q_offset=m_vis if is_last else 0,
                    m_vision=m_vis, vis_mask=vis_mask, txt_mask=txt_mask, depth_res_layer=d_res
                )
                if idx == 5 and return_ids and self.ids_head is not None:
                    ids_hidden = x[:, :n_text] if is_last else x[:, m_vis:]

        if (
            use_tpu_per_layer
            and ocr_labels is not None
            and valid_idx is None
            and valid_mask is None
            and ids_mask is None
            and return_ids
            and self.ids_head is not None
            and ids_hidden is not None
        ):
            loss_fn = _get_tpu_loss_head_fn(self.final_norm.eps, self.ids_norm.eps, label_smoothing)
            return loss_fn(
                x,
                self.final_norm.weight,
                self.output_head.weight,
                ocr_labels,
                ids_hidden,
                self.ids_norm.weight,
                self.ids_head.weight,
            )

        text_hidden = x
        if valid_idx is not None:
            text_hidden = text_hidden.reshape(-1, self.d_model).index_select(0, valid_idx)
        elif valid_mask is not None:
            text_hidden = text_hidden.reshape(-1, self.d_model)[valid_mask.reshape(-1)]

        normed_hidden = self.final_norm(text_hidden)
        if ocr_labels is not None:
            if valid_idx is not None or valid_mask is not None:
                ocr_out = _chunked_linear_ce_loss(
                    normed_hidden.reshape(-1, self.d_model),
                    self.output_head.weight,
                    ocr_labels.reshape(-1),
                    label_smoothing=label_smoothing,
                    chunk_size=2048,
                )
            else:
                ocr_out = _chunked_masked_ce_loss(
                    normed_hidden.reshape(-1, self.d_model),
                    self.output_head.weight,
                    ocr_labels.reshape(-1),
                    label_smoothing=label_smoothing,
                    chunk_size=2048,
                )
        else:
            ocr_out = F.linear(normed_hidden, self.output_head.weight.to(normed_hidden.dtype))

        if return_ids and self.ids_head is not None and ids_hidden is not None:
            if valid_idx is not None and ids_sub_idx is not None:
                ids_orig_idx = valid_idx.index_select(0, ids_sub_idx)
                ids_hidden = ids_hidden.reshape(-1, self.d_model).index_select(0, ids_orig_idx)
            else:
                eff_ids_mask = ids_mask if ids_mask is not None else valid_mask
                if eff_ids_mask is not None:
                    ids_hidden = ids_hidden.reshape(-1, self.d_model)[eff_ids_mask.reshape(-1)]
            ids_normed = self.ids_norm(ids_hidden)
            ids_logits = F.linear(ids_normed, self.ids_head.weight.to(ids_normed.dtype))
            return ocr_out, ids_logits
        return ocr_out


class _FastVision:
    PACK_THRESHOLD = 0.05
    POS_CACHE = 256

    def __init__(self, vm_model, dtype):
        vm = getattr(vm_model, "vision_model", vm_model)
        cfg = vm_model.config
        emb = vm.embeddings
        if not isinstance(emb.patch_embedding, nn.Linear):
            raise TypeError("unsupported Siglip2 layout")
        dt = self.dtype = dtype
        self.D, self.H = cfg.hidden_size, cfg.num_attention_heads
        self.hd = self.D // self.H
        self.eps = cfg.layer_norm_eps
        self.act = ACT2FN[cfg.hidden_act]
        c = lambda t: t.detach().to(dt).contiguous()
        self.patch_w, self.patch_b = c(_P(emb.patch_embedding.weight)), c(_P(emb.patch_embedding.bias))
        self.pos = _P(emb.position_embedding.weight).detach().float()
        self.pos_side = int(round(self.pos.shape[0] ** 0.5))
        self.layers = []
        for ly in vm.encoder.layers:
            at = ly.self_attn
            self.layers.append(SimpleNamespace(
                ln1_w=c(_P(ly.layer_norm1.weight)), ln1_b=c(_P(ly.layer_norm1.bias)),
                w_qkv=c(torch.cat([_P(at.q_proj.weight), _P(at.k_proj.weight), _P(at.v_proj.weight)], 0)),
                b_qkv=c(torch.cat([_P(at.q_proj.bias), _P(at.k_proj.bias), _P(at.v_proj.bias)], 0)),
                w_o=c(_P(at.out_proj.weight)), b_o=c(_P(at.out_proj.bias)),
                ln2_w=c(_P(ly.layer_norm2.weight)), ln2_b=c(_P(ly.layer_norm2.bias)),
                fc1_w=c(_P(ly.mlp.fc1.weight)), fc1_b=c(_P(ly.mlp.fc1.bias)),
                fc2_w=c(_P(ly.mlp.fc2.weight)), fc2_b=c(_P(ly.mlp.fc2.bias))
            ))
        self.post_w, self.post_b = c(_P(vm.post_layernorm.weight)), c(_P(vm.post_layernorm.bias))
        self._pos_cache = OrderedDict()

    def pos_embed(self, h: int, w: int) -> torch.Tensor:
        key = (h, w)
        t = self._pos_cache.get(key)
        if t is not None:
            self._pos_cache.move_to_end(key)
            return t
        pe = self.pos.view(self.pos_side, self.pos_side, -1).permute(2, 0, 1)[None]
        t = F.interpolate(pe, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
        t = t.reshape(self.D, h * w).t().contiguous().to(self.dtype)
        self._pos_cache[key] = t
        while len(self._pos_cache) > self.POS_CACHE:
            self._pos_cache.popitem(last=False)
        return t

    def forward(self, pixel_values: torch.Tensor, shapes: List[Tuple[int, int]], return_states: bool = False):
        dev, dt, D, H, hd, eps = pixel_values.device, self.dtype, self.D, self.H, self.hd, self.eps
        b, n, _ = pixel_values.shape
        hw = [h * w for h, w in shapes]
        pad = b * n - sum(hw)
        pack = (dev.type != "tpu") and (b > 1) and (pad > self.PACK_THRESHOLD * b * n) and not return_states

        mask = None
        if pack:
            x = F.linear(torch.cat([pixel_values[i, :l] for i, l in enumerate(hw)], 0).to(dt),
                         self.patch_w, self.patch_b)
            offs = [0]
            for l in hw:
                offs.append(offs[-1] + l)
            for i, (h, w) in enumerate(shapes):
                if hw[i]:
                    x[offs[i]:offs[i] + hw[i]].add_(self.pos_embed(h, w))
            base = torch.tensor(offs[:-1], dtype=torch.long, device=dev)
        else:
            x = F.linear(pixel_values.to(dt), self.patch_w, self.patch_b)
            if dev.type == "tpu":
                x = x + batched_antialiased_pos_embed(self.pos.to(dev), self.pos_side, shapes, n, dt)
            else:
                for i, (h, w) in enumerate(shapes):
                    if hw[i]:
                        x[i, :hw[i]].add_(self.pos_embed(h, w))
            base = torch.arange(b, device=dev) * n
            if pad > 0:
                lens = torch.tensor(hw, dtype=torch.long, device=dev)
                valid = (torch.arange(n, device=dev)[None] < lens[:, None])[:, None, None, :]
                zero_dt = torch.zeros((), dtype=dt, device=dev)
                neginf_dt = torch.full((), float("-inf"), dtype=dt, device=dev)
                mask = torch.where(valid, zero_dt, neginf_dt)

        states = [] if return_states else None
        for L in self.layers:
            if return_states:
                states.append(x.reshape(-1, D).clone())
            h = _ln(x, L.ln1_w, L.ln1_b, eps)
            qkv = F.linear(h, L.w_qkv, L.b_qkv)
            if pack:
                a = torch.empty_like(h)
                off = 0
                for l in hw:
                    if l:
                        q, k, v = qkv[off:off + l].view(l, 3, H, hd).permute(1, 2, 0, 3).unbind(0)
                        a[off:off + l] = F.scaled_dot_product_attention(q, k, v).transpose(0, 1).reshape(l, D)
                    off += l
            else:
                q, k, v = qkv.view(b, n, 3, H, hd).permute(2, 0, 3, 1, 4).unbind(0)
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(b, n, D)
            x = x + F.linear(a, L.w_o, L.b_o)
            h = _ln(x, L.ln2_w, L.ln2_b, eps)
            x = x + F.linear(self.act(F.linear(h, L.fc1_w, L.fc1_b)), L.fc2_w, L.fc2_b)

        x = _ln(x, self.post_w, self.post_b, eps)
        if return_states:
            return x.reshape(-1, D), base, states
        return x.reshape(-1, D), base


class _HFVision:
    def __init__(self, vm_model, dtype):
        self.dtype = dtype
        self.m = vm_model if next(vm_model.parameters()).dtype == dtype else copy.deepcopy(vm_model).to(dtype)
        self.m.eval()

    def forward(self, pixel_values, shapes: List[Tuple[int, int]], return_states: bool = False):
        dev = pixel_values.device
        b, n, _ = pixel_values.shape
        ss_gpu = torch.tensor(shapes, dtype=torch.long, device=dev)
        lens = ss_gpu[:, 0] * ss_gpu[:, 1]
        am = (torch.arange(n, device=dev)[None] < lens[:, None]).long()
        out = self.m(pixel_values=pixel_values.to(self.dtype), pixel_attention_mask=am,
                     spatial_shapes=ss_gpu, output_hidden_states=return_states)
        flat = out.last_hidden_state.reshape(b * n, -1)
        base = torch.arange(b, device=dev) * n
        if return_states:
            vm = getattr(self.m, "vision_model", self.m)
            n_depths = len(vm.encoder.layers)
            states = [h.reshape(b * n, -1) for h in out.hidden_states[:n_depths]]
            return flat, base, states
        return flat, base


class _FastEngine:
    MAX_STATES = 32
    ROPE_CACHE = 256

    def __init__(self, model, dtype: torch.dtype):
        dec = model.decoder
        dev = next(model.parameters()).device
        self.device, self.dtype = dev, dtype
        self.text_rope_offset = float(getattr(dec, "text_rope_offset", TEXT_ROPE_OFFSET))
        dt = dtype

        try:
            self.vision = _FastVision(model.vision_encoder, dt)
        except Exception:
            self.vision = _HFVision(model.vision_encoder, dt)

        pj = dec.projector
        self.pj_norm_w = _P(pj.norm.weight).detach().to(dt).contiguous()
        self.pj_norm_b = _P(pj.norm.bias).detach().to(dt).contiguous()
        self.pj_norm_eps = pj.norm.eps
        self.pj_w1 = _P(pj.mlp[0].weight).detach().to(dt).contiguous()
        self.pj_w2 = _P(pj.mlp[2].weight).detach().to(dt).contiguous()
        self.pj_out_w = _P(pj.out_norm.weight).detach().float().contiguous()
        self.pj_out_eps = pj.out_norm.eps

        dw_w = _P(pj.dw_weight).detach()
        dw_b = _P(pj.dw_bias).detach()
        if torch.isfinite(dw_w).all() and torch.isfinite(dw_b).all() and bool((dw_w.abs().max() > 0) or (dw_b.abs().max() > 0)):
            self.pj_dw_w = dw_w.to(dt).contiguous()
            self.pj_dw_b = dw_b.to(dt).contiguous()
        else:
            self.pj_dw_w = None
            self.pj_dw_b = None

        cf = getattr(pj, "causal_flow", None)
        if cf is not None and bool(_P(cf.flow_gate).detach().abs().max() > 0):
            self.has_cf = True
            self.cf_n_heads = cf.n_heads
            self.cf_d_head = cf.d_head
            self.cf_norm_w = _P(cf.norm.weight).detach().float().contiguous()
            self.cf_norm_eps = cf.norm.eps
            self.cf_wqkv = _P(cf.wqkv.weight).detach().to(dt).contiguous()
            cf_gate = _P(cf.flow_gate).detach().float()
            self.cf_wo_gated = (_P(cf.wo.weight).detach().float() * cf_gate[:, None]).to(dt).contiguous()
        else:
            self.has_cf = False

        df = getattr(dec, "depth_fusion", None)
        if df is not None:
            df_gamma = _P(df.gamma).detach().float()
            df_logits = _P(df.depth_logits).detach().float()
            df_wo = _P(df.wo.weight).detach()
            if (
                torch.isfinite(df_gamma).all()
                and torch.isfinite(df_logits).all()
                and torch.isfinite(df_wo).all()
                and bool(df_gamma.abs().max() > 0)
            ):
                self.df_norm_w = [_P(n.weight).detach().float().contiguous() for n in df.norms]
                self.df_norm_eps = df.norms[0].eps if len(df.norms) > 0 else 1e-6
                self.df_alpha = df_logits.softmax(dim=-1).to(dt).contiguous()
                self.df_wo = df_wo.to(dt).contiguous()
                self.df_gamma = df_gamma.contiguous()
            else:
                self.df_norm_w = None
        else:
            self.df_norm_w = None

        raw_layers = [getattr(ly, "_orig_mod", ly) for ly in dec.layers]
        a0 = raw_layers[0].attn
        self.hq, self.hkv, self.dh = a0.h_q, a0.h_kv, a0.d_head
        self.g = self.hq // self.hkv
        self.nqk = self.hq + self.hkv
        self.d_axis = self.dh // 2

        self.head_w = _P(dec.output_head.weight).detach().to(dt).contiguous()
        if dec.token_embeddings.weight.data_ptr() == dec.output_head.weight.data_ptr():
            self.emb_w = self.head_w
        else:
            self.emb_w = _P(dec.token_embeddings.weight).detach().to(dt).contiguous()

        self.layers = []
        for ly in raw_layers:
            at, ff = ly.attn, ly.ffn
            qk_w = torch.cat([
                _P(at.q_norm.weight).detach().expand(self.hq, -1),
                _P(at.k_norm.weight).detach().expand(self.hkv, -1)
            ], 0).float().contiguous()
            attn_res = _P(ly.attn_res_scale).detach().float()
            ffn_res = _P(ly.ffn_res_scale).detach().float()
            w_o_scaled = (_P(at.w_o.weight).detach().float() * attn_res[:, None]).to(dt).contiguous()
            w_down_scaled = (_P(ff.w_down.weight).detach().float() * ffn_res[:, None]).to(dt).contiguous()

            self.layers.append(SimpleNamespace(
                attn_norm_w=_P(ly.attn_norm.weight).detach().float().contiguous(),
                w_qkv=torch.cat([_P(at.w_q.weight), _P(at.w_k.weight), _P(at.w_v.weight)], 0).detach().to(dt).contiguous(),
                qk_norm_w=qk_w,
                w_o=w_o_scaled,
                ffn_norm_w=_P(ly.ffn_norm.weight).detach().float().contiguous(),
                w_gu=torch.cat([_P(ff.w_gate.weight), _P(ff.w_up.weight)], 0).detach().to(dt).contiguous(),
                w_down=w_down_scaled,
            ))
        self.final_norm_w = _P(dec.final_norm.weight).detach().float().contiguous()

        self._states = OrderedDict()
        self._rope_cache = OrderedDict()
        self._cap_stream = None
        self._graph_failed = False

    def _get_prefill_rope(self, new_shapes: torch.Tensor, ss_list: List[Tuple[int, int]], m: int):
        if len(ss_list) == 1:
            h, w = ss_list[0]
            ho, wo = (h + 1) // 2, (w + 1) // 2
            key = (ho, wo, m)
            cached = self._rope_cache.get(key)
            if cached is not None:
                self._rope_cache.move_to_end(key)
                return cached
            cos, sin = compute_batch_2d_mrope_freqs(
                new_shapes, m, 1, d_head=2 * self.d_axis, device=self.device, text_offset=self.text_rope_offset
            )
            self._rope_cache[key] = (cos, sin)
            while len(self._rope_cache) > self.ROPE_CACHE:
                self._rope_cache.popitem(last=False)
            return cos, sin
        return compute_batch_2d_mrope_freqs(
            new_shapes, m, 1, d_head=2 * self.d_axis, device=self.device, text_offset=self.text_rope_offset
        )

    def _ffn(self, L, x):
        xn = _rms(x, L.ffn_norm_w).to(self.dtype)
        g, u = F.linear(xn, L.w_gu).chunk(2, dim=-1)
        return x + F.linear(F.silu(g) * u, L.w_down)

    def _project(self, gathered_3072, new_shapes):
        dt = self.dtype
        x = _ln(gathered_3072.to(dt), self.pj_norm_w, self.pj_norm_b, self.pj_norm_eps)
        x = F.linear(F.gelu(F.linear(x, self.pj_w1)), self.pj_w2)
        if self.pj_dw_w is not None:
            bb, L, _ = x.shape
            base_comp = torch.arange(bb, device=self.device, dtype=torch.long) * L
            x = _dw_gather_mix_compiled(
                x.reshape(bb * L, -1), base_comp, new_shapes[:, 0], new_shapes[:, 1], L, self.pj_dw_w, self.pj_dw_b
            )
        if self.has_cf:
            bb, L, d = x.shape
            h = _rms(x.float(), self.cf_norm_w, self.cf_norm_eps).to(dt)
            qkv = F.linear(h, self.cf_wqkv)
            q, k, v = _vision_qkv_split(qkv, self.cf_n_heads, self.cf_d_head)
            mask = VisualCausalFlow.build_dual_causal_mask(new_shapes, L, self.cf_n_heads, dt)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bb, L, d)
            x = x + F.linear(attn_out, self.cf_wo_gated)
        return _rms(x.float(), self.pj_out_w, self.pj_out_eps)

    def _depth_fuse(self, states, patch_idx, b, m):
        dt = self.dtype
        idx00, idx01, idx10, idx11 = patch_idx
        projected = []
        for s, w in zip(states[:len(self.df_norm_w)], self.df_norm_w):
            s_norm = _pool_2x2_enc_state(s, idx00, idx01, idx10, idx11, b, m, w, self.df_norm_eps).to(dt)
            projected.append(F.linear(s_norm, self.df_wo))
        P = torch.stack(projected, dim=0)
        f = torch.einsum("jl,lbmd->jbmd", self.df_alpha, P).float()
        return f * self.df_gamma[:, None, None, :]

    @staticmethod
    def _text_tables(n: int, d_axis: int, dev, text_offset: float = TEXT_ROPE_OFFSET):
        if dev.type == "tpu":
            freqs = 1.0 / (10000.0 ** (torch.arange(0, d_axis, 2, device=dev, dtype=torch.float32) / d_axis))
        else:
            freqs = _inv_freq(d_axis, 10000.0, str(dev), torch.is_inference_mode_enabled())
        t = torch.arange(n, device=dev, dtype=torch.float32) + text_offset
        a = torch.outer(t, freqs)
        a = torch.cat([a, a], dim=-1)
        return a.cos().contiguous(), a.sin().contiguous()

    def _get_state(self, b, L_total, max_new, eos, pad, use_graph):
        key = (b, L_total, max_new, eos, pad, use_graph)
        st = self._states.get(key)
        if st is not None:
            self._states.move_to_end(key)
            return st
        dev, dt = self.device, self.dtype
        kv = [(torch.zeros(b, self.hkv, L_total, self.dh, dtype=dt, device=dev),
               torch.zeros(b, self.hkv, L_total, self.dh, dtype=dt, device=dev)) for _ in self.layers]
        cos_t, sin_t = self._text_tables(max_new + 1, self.d_axis, dev, self.text_rope_offset)
        st = SimpleNamespace(
            kv=kv, tok=torch.zeros(b, dtype=torch.long, device=dev),
            step=torch.zeros(1, dtype=torch.long, device=dev),
            cidx=torch.zeros(1, dtype=torch.long, device=dev),
            unfinished=torch.ones(b, dtype=torch.bool, device=dev),
            out=torch.full((b, max_new + 1), pad, dtype=torch.long, device=dev),
            base_valid=torch.ones(b, L_total, dtype=torch.bool, device=dev),
            ar=torch.arange(L_total, device=dev),
            txt_cos=cos_t, txt_sin=sin_t, eos=eos, pad=pad, graph=None, need_mask=True
        )
        if use_graph:
            try:
                self._capture(st)
            except Exception as e:
                self._graph_failed = True
                st.graph = None
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                warnings.warn(f"CUDA-graph capture failed ({type(e).__name__}: {str(e)[:200]}); falling back to eager.")
        self._states[key] = st
        while len(self._states) > self.MAX_STATES:
            self._states.popitem(last=False)
        return st

    @staticmethod
    def _reset_dummy(st):
        st.step.zero_(); st.cidx.zero_(); st.tok.zero_()
        st.unfinished.fill_(True); st.base_valid.fill_(True); st.out.fill_(st.pad)

    def _capture(self, st):
        if self._cap_stream is None:
            self._cap_stream = torch.cuda.Stream()
        s = self._cap_stream
        torch.cuda.synchronize()
        with torch.cuda.stream(s):
            for _ in range(3):
                self._reset_dummy(st)
                self.decode_step(st)
        s.synchronize()
        self._reset_dummy(st)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s, capture_error_mode="thread_local"):
            self.decode_step(st)
        st.graph = g

    def decode_step(self, st, kv_len=None):
        b = st.tok.shape[0]
        hq, hkv, dh, g, nqk = self.hq, self.hkv, self.dh, self.g, self.nqk
        dt = self.dtype

        x = F.embedding(st.tok.unsqueeze(1), self.emb_w).float()
        cos = st.txt_cos.index_select(0, st.step).view(1, 1, -1)
        sin = st.txt_sin.index_select(0, st.step).view(1, 1, -1)
        if kv_len is None:
            mask_bool = (st.base_valid & (st.ar[None, :] <= st.cidx))[:, None, None, :]
            if self.device.type == "tpu":
                zero_dt = torch.zeros((), dtype=dt, device=self.device)
                neginf_dt = torch.full((), float("-inf"), dtype=dt, device=self.device)
                mask = torch.where(mask_bool, zero_dt, neginf_dt)
            else:
                mask = mask_bool
            sl = slice(None)
        else:
            mask = st.base_valid[:, :kv_len][:, None, None, :] if st.need_mask else None
            sl = slice(0, kv_len)

        for li, L in enumerate(self.layers):
            xn = _rms(x, L.attn_norm_w).to(dt)
            qkv = F.linear(xn, L.w_qkv)
            qk = _norm_rope(qkv[..., :nqk * dh].unflatten(-1, (nqk, dh)), L.qk_norm_w, cos, sin, dt)
            v = qkv[..., nqk * dh:].unflatten(-1, (hkv, dh))
            kc, vc = st.kv[li]
            kc.index_copy_(2, st.cidx, qk[:, :, hq:].transpose(1, 2))
            vc.index_copy_(2, st.cidx, v.transpose(1, 2))
            qg = qk[:, 0, :hq].reshape(b, hkv, g, dh)
            o = F.scaled_dot_product_attention(qg, kc[:, :, sl], vc[:, :, sl], attn_mask=mask).reshape(b, 1, hq * dh)
            x = x + F.linear(o, L.w_o)
            x = self._ffn(L, x)

        logits = F.linear(_rms(x, self.final_norm_w).to(dt)[:, 0], self.head_w)
        nxt = logits.argmax(-1).masked_fill(~st.unfinished, st.pad)
        st.out.index_copy_(1, st.step + 1, nxt.unsqueeze(1))
        st.unfinished.copy_(st.unfinished & (nxt != st.eos) & (nxt != st.pad))
        st.tok.copy_(nxt)
        st.step.add_(1)
        st.cidx.add_(1)

    def prefill(self, x, vis_valid, need_mask, cos, sin, st, m, depth_res=None):
        b, s, _ = x.shape
        hq, hkv, dh, g, nqk = self.hq, self.hkv, self.dh, self.g, self.nqk
        qd = hq * dh
        dt = self.dtype
        vmask = allmask = None
        if need_mask:
            vmask_b = vis_valid[:, None, None, :]
            allmask_b = torch.cat([vis_valid, torch.ones((b, 1), dtype=torch.bool, device=x.device)], 1)[:, None, None, :]
            if self.device.type == "tpu":
                zero_dt = torch.zeros((), dtype=dt, device=x.device)
                neginf_dt = torch.full((), float("-inf"), dtype=dt, device=x.device)
                vmask = torch.where(vmask_b, zero_dt, neginf_dt)
                allmask = torch.where(allmask_b, zero_dt, neginf_dt)
            else:
                vmask = vmask_b
                allmask = allmask_b
        n = len(self.layers)

        for li, L in enumerate(self.layers):
            if depth_res is not None:
                x[:, :m].add_(depth_res[li])
            last = li == n - 1
            xn = _rms(x, L.attn_norm_w).to(dt)
            if not last:
                qkv = F.linear(xn, L.w_qkv)
                qk = _norm_rope(qkv[..., :nqk * dh].unflatten(-1, (nqk, dh)), L.qk_norm_w, cos, sin, dt)
                v = qkv[..., nqk * dh:].unflatten(-1, (hkv, dh))
                q, k = qk[:, :, :hq], qk[:, :, hq:]
            else:
                kv = F.linear(xn, L.w_qkv[qd:])
                q = _norm_rope(F.linear(xn[:, -1:], L.w_qkv[:qd]).unflatten(-1, (hq, dh)),
                               L.qk_norm_w[:hq], cos[:, -1:], sin[:, -1:], dt)
                k = _norm_rope(kv[..., :hkv * dh].unflatten(-1, (hkv, dh)),
                               L.qk_norm_w[hq:], cos, sin, dt)
                v = kv[..., hkv * dh:].unflatten(-1, (hkv, dh))

            k_t, v_t = k.transpose(1, 2), v.transpose(1, 2)
            kc, vc = st.kv[li]
            kc[:, :, :s].copy_(k_t)
            vc[:, :, :s].copy_(v_t)

            q_b = q[:, -1].reshape(b, hkv, g, dh)
            o_b = F.scaled_dot_product_attention(q_b, k_t, v_t, attn_mask=allmask).reshape(b, 1, qd)
            if not last:
                o_v = _sdpa_gqa(q[:, :m].transpose(1, 2), k_t[:, :, :m], v_t[:, :, :m], vmask)
                o = torch.cat([o_v.transpose(1, 2).reshape(b, m, qd), o_b], dim=1)
            else:
                o = o_b
                x = x[:, -1:]
            x = x + F.linear(o, L.w_o)
            x = self._ffn(L, x)

        return F.linear(_rms(x, self.final_norm_w).to(dt)[:, 0], self.head_w)

    def run(self, pixel_values, pixel_attention_mask, spatial_shapes, bos, eos, pad, max_new, use_graph):
        dev = self.device
        is_tpu = dev.type == "tpu"
        use_graph = use_graph and (not is_tpu) and not self._graph_failed
        ss_cpu = (
            spatial_shapes
            if spatial_shapes.device.type == "cpu"
            else spatial_shapes.detach().to("cpu", torch.long)
        )
        ss_list = [(int(r[0]), int(r[1])) for r in ss_cpu.tolist()]
        n_valid = pixel_values.shape[1] if is_tpu else max(h * w for h, w in ss_list)

        if self.df_norm_w is not None:
            flat, base, vis_states = self.vision.forward(pixel_values[:, :n_valid], ss_list, return_states=True)
        else:
            flat, base = self.vision.forward(pixel_values[:, :n_valid], ss_list)
            vis_states = None

        bucket = 32 if is_tpu else (16 if use_graph else 1)
        gathered, new_shapes, lens, lens_list, m, patch_idx = DSCProjector.gather_patches(
            flat, base, ss_cpu, bucket=bucket, ss_list=ss_list
        )
        need_mask = any(l < m for l in lens_list)
        b = len(ss_list)

        vis_emb = self._project(gathered, new_shapes)
        depth_res = self._depth_fuse(vis_states, patch_idx, b, m) if vis_states is not None else None
        bos_emb = F.embedding(torch.full((b, 1), bos, dtype=torch.long, device=dev), self.emb_w).float()
        x = torch.cat([vis_emb, bos_emb], dim=1)
        cos, sin = self._get_prefill_rope(new_shapes, ss_list, m)

        L_total = ((m + max_new + 1 + 127) // 128) * 128 if is_tpu else (m + max_new + 1)
        st = self._get_state(b, L_total, max_new, eos, pad, use_graph)
        vis_valid = torch.arange(m, device=dev)[None] < lens[:, None]
        st.base_valid.fill_(True)
        st.base_valid[:, :m] = vis_valid
        st.out.fill_(pad)
        st.out[:, 0] = bos
        st.step.fill_(1)
        st.cidx.fill_(m + 1)
        st.need_mask = need_mask

        logits = self.prefill(x, vis_valid, need_mask, cos, sin, st, m, depth_res=depth_res)
        nxt = logits.argmax(-1)
        st.out[:, 1] = nxt
        st.unfinished.copy_((nxt != eos) & (nxt != pad))
        st.tok.copy_(nxt)

        for i in range(1, max_new):
            if is_tpu:
                if (i in (16, 32, 48, 64, 80, 96, 112)) and not bool(st.unfinished.any()):
                    break
                self.decode_step(st, kv_len=None)
            else:
                if (i in (2, 5, 9, 14, 20) or (i > 20 and (i - 20) % 8 == 0)) and not bool(st.unfinished.any()):
                    break
                if st.graph is not None:
                    st.graph.replay()
                else:
                    self.decode_step(st, kv_len=m + i + 1)
        return st.out.cpu()


@lru_cache(maxsize=1)
def _cpu_has_fast_bf16() -> bool:
    tcpu = getattr(torch, "cpu", None)
    for name in ("_is_amx_bf16_supported", "_is_amx_tile_supported", "_is_avx512_bf16_supported"):
        fn = getattr(tcpu, name, None)
        if fn is not None:
            try:
                if fn():
                    return True
            except Exception:
                pass
    try:
        with open("/proc/cpuinfo") as f:
            flags = f.read()
        return any(t in flags for t in ("amx_bf16", "amx_tile", "avx512_bf16"))
    except Exception:
        return False


def _ambient_autocast_dtype(device_type: str):
    if device_type not in ("cpu", "cuda", "tpu"):
        return None
    try:
        if torch.is_autocast_enabled(device_type):
            return torch.get_autocast_dtype(device_type)
        return None
    except Exception:
        return None


def _default_dtype(device: torch.device) -> torch.dtype:
    amb = _ambient_autocast_dtype(device.type)
    if amb is not None:
        return amb
    if device.type == "tpu":
        return torch.bfloat16
    if device.type in ("cuda", "mps"):
        return torch.float16
    if device.type == "cpu" and _cpu_has_fast_bf16():
        return torch.bfloat16
    return torch.float32


def _no_autocast(device_type: str):
    if device_type in ("cpu", "cuda", "tpu"):
        return torch.autocast(device_type=device_type, enabled=False)
    return contextlib.nullcontext()


def _is_oom(e: Exception) -> bool:
    return isinstance(e, MemoryError) or type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


class HayaiModel(PreTrainedModel):
    config_class = HayaiConfig

    def __init__(self, config: HayaiConfig):
        super().__init__(config)
        vcfg = getattr(config, "vision_config", None)
        if isinstance(vcfg, dict):
            vcfg = Siglip2VisionConfig(**vcfg)
        if vcfg is None:
            vcfg = Siglip2VisionConfig.from_pretrained("google/siglip2-base-patch16-naflex")
        try:
            vcfg._attn_implementation = "sdpa"
        except Exception:
            pass
        self.vision_encoder = Siglip2VisionModel(vcfg)
        n_vision_layers = getattr(config, "n_vision_layers", getattr(vcfg, "num_hidden_layers", 12))
        downscale_factor = getattr(config, "downscale_factor", 2)
        text_rope_offset = getattr(config, "text_rope_offset", TEXT_ROPE_OFFSET)
        self.decoder = VisualCausalOCRDecoder(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            d_vision=config.d_vision,
            d_ffn=config.d_ffn,
            n_layers=config.n_layers,
            num_ids_classes=getattr(config, "num_ids_classes", 226),
            n_vision_layers=n_vision_layers,
            downscale_factor=downscale_factor,
            text_rope_offset=text_rope_offset,
        )
        self._engines = {}
        self.post_init()
        self.tie_weights()

    def _init_weights(self, module):
        if isinstance(module, DSCProjector):
            module.reset_dw_parameters()
        elif isinstance(module, VisualCausalFlow):
            module.reset_parameters()
        elif isinstance(module, StaticDepthFusion):
            module.reset_parameters()
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)
        elif isinstance(module, DecoderLayer):
            nn.init.ones_(module.attn_res_scale)
            nn.init.ones_(module.ffn_res_scale)

    @staticmethod
    def _sanitize_special_modules(model, state_dict=None):
        if not hasattr(model, "decoder"):
            return
        with torch.no_grad():
            pj = getattr(model.decoder, "projector", None)
            if pj is not None:
                if (state_dict is not None and "decoder.projector.dw_weight" not in state_dict) or not torch.isfinite(pj.dw_weight).all() or pj.dw_weight.abs().max() > 10.0:
                    pj.dw_weight.zero_()
                if (state_dict is not None and "decoder.projector.dw_bias" not in state_dict) or not torch.isfinite(pj.dw_bias).all() or pj.dw_bias.abs().max() > 10.0:
                    pj.dw_bias.zero_()
                cf = getattr(pj, "causal_flow", None)
                if cf is not None:
                    if (state_dict is not None and "decoder.projector.causal_flow.flow_gate" not in state_dict) or not torch.isfinite(cf.flow_gate).all() or cf.flow_gate.abs().max() > 10.0:
                        cf.reset_parameters()

            df = getattr(model.decoder, "depth_fusion", None)
            if df is not None:
                if (state_dict is not None and "decoder.depth_fusion.gamma" not in state_dict) or not torch.isfinite(df.gamma).all() or df.gamma.abs().max() > 10.0:
                    df.gamma.zero_()
                if (state_dict is not None and "decoder.depth_fusion.depth_logits" not in state_dict) or not torch.isfinite(df.depth_logits).all() or df.depth_logits.abs().max() > 100.0:
                    df.depth_logits.zero_()
                if (state_dict is not None and "decoder.depth_fusion.wo.weight" not in state_dict) or not torch.isfinite(df.wo.weight).all() or df.wo.weight.abs().max() > 10.0:
                    nn.init.normal_(df.wo.weight, mean=0.0, std=df.d_vision ** -0.5)
                for i, norm in enumerate(df.norms):
                    key = f"decoder.depth_fusion.norms.{i}.weight"
                    if (state_dict is not None and key not in state_dict) or not torch.isfinite(norm.weight).all() or norm.weight.abs().max() > 100.0:
                        nn.init.ones_(norm.weight)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        model = super().from_pretrained(*args, **kwargs)
        cls._sanitize_special_modules(model)
        return model

    def drop_ids_head(self):
        if hasattr(self, "decoder"):
            self.decoder.ids_head = None
            self.decoder.ids_norm = None

    def reset_inference_cache(self):
        self.__dict__["_engines"] = {}
        self.__dict__["_failed_dtypes"] = set()

    def _apply(self, fn, *args, **kwargs):
        self.reset_inference_cache()
        return super()._apply(fn, *args, **kwargs)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self.reset_inference_cache()
        has_wrapper = any(k.startswith("vision_encoder.vision_model.") for k in self.state_dict().keys())
        ckpt_has_wrapper = any(k.startswith("vision_encoder.vision_model.") for k in state_dict.keys())
        if has_wrapper and not ckpt_has_wrapper:
            state_dict = {
                (k.replace("vision_encoder.", "vision_encoder.vision_model.", 1)
                 if k.startswith("vision_encoder.") and not k.startswith("vision_encoder.vision_model.")
                 else k): v
                for k, v in state_dict.items()
            }
        elif not has_wrapper and ckpt_has_wrapper:
            state_dict = {
                k.replace("vision_encoder.vision_model.", "vision_encoder.", 1): v
                for k, v in state_dict.items()
            }
        res = super().load_state_dict(state_dict, strict=False, assign=assign)
        self._sanitize_special_modules(self, state_dict=state_dict)
        return res

    def train(self, mode: bool = True):
        if mode:
            self.reset_inference_cache()
        return super().train(mode)

    def _forward_vision_train(
        self,
        pixel_values: torch.Tensor,
        pixel_attention_mask: torch.Tensor,
        spatial_shapes: torch.Tensor,
        ss_list: Optional[List[Tuple[int, int]]] = None,
        pos_weights: Optional[torch.Tensor] = None,
        use_vis_ckpt: Optional[bool] = None,
    ) -> list:
        vm = getattr(self.vision_encoder, "vision_model", self.vision_encoder)
        emb = vm.embeddings
        b, n_max, _ = pixel_values.shape
        dev = pixel_values.device

        hw = None
        if pos_weights is not None:
            n_valid = n_max
        else:
            if ss_list is None:
                ss_cpu = (spatial_shapes if spatial_shapes.device.type == "cpu"
                          else spatial_shapes.detach().to("cpu", torch.long))
                ss_list = [(int(r[0]), int(r[1])) for r in ss_cpu.tolist()]
            hw = [h * w for h, w in ss_list]
            max_hw = max(hw) if hw else n_max
            n_valid = min(n_max, max(8, ((max_hw + 7) // 8) * 8))
            if n_valid < n_max:
                pixel_values = pixel_values[:, :n_valid]

        x = F.linear(
            pixel_values,
            emb.patch_embedding.weight.to(pixel_values.dtype),
            emb.patch_embedding.bias.to(pixel_values.dtype) if emb.patch_embedding.bias is not None else None,
        )
        dt = x.dtype
        D = x.shape[-1]

        pos_w = emb.position_embedding.weight
        pos_side = getattr(emb, "position_embedding_size", int(round(pos_w.shape[0] ** 0.5)))
        if pos_weights is not None:
            n_src = pos_side * pos_side
            pos_embeds = torch.matmul(pos_weights.to(dt), pos_w.reshape(n_src, -1).to(dt))
        else:
            pos_embeds = batched_antialiased_pos_embed(pos_w, pos_side, ss_list, n_valid, dt)
        x = x + pos_embeds

        has_pad = (pos_weights is not None) or (hw is not None and any(l < n_valid for l in hw))
        if has_pad:
            ss_gpu = spatial_shapes if spatial_shapes.device == dev else spatial_shapes.to(dev, non_blocking=True)
            lens_gpu = (ss_gpu[:, 0] * ss_gpu[:, 1]).unsqueeze(1)
            valid = torch.arange(n_valid, device=dev).unsqueeze(0) < lens_gpu
            zero_dt = torch.zeros((), dtype=dt, device=dev)
            neginf_dt = torch.full((), float("-inf"), dtype=dt, device=dev)
            attn_mask = torch.where(valid[:, None, None, :], zero_dt, neginf_dt).expand(b, 1, n_valid, n_valid)
        else:
            attn_mask = None

        H = vm.config.num_attention_heads
        hd = D // H
        eps = vm.config.layer_norm_eps
        is_gelu_tanh = vm.config.hidden_act in ("gelu_pytorch_tanh", "gelu_new")
        act_fn = _vision_gelu_tanh if is_gelu_tanh else ACT2FN[vm.config.hidden_act]
        if use_vis_ckpt is not None:
            use_ckpt = bool(use_vis_ckpt) and self.training
        else:
            use_ckpt = (
                (getattr(self.vision_encoder, "is_gradient_checkpointing", False)
                 or getattr(vm, "is_gradient_checkpointing", False))
                and self.training
            )

        def _run_layer(ly, hidden, mask):
            bsz, nv, dim = hidden.shape
            at = ly.self_attn
            h = _ln(hidden, ly.layer_norm1.weight, ly.layer_norm1.bias, eps)
            w_qkv = torch.cat([at.q_proj.weight.to(dt), at.k_proj.weight.to(dt), at.v_proj.weight.to(dt)], dim=0)
            b_qkv = torch.cat([at.q_proj.bias.to(dt), at.k_proj.bias.to(dt), at.v_proj.bias.to(dt)], dim=0)
            qkv = F.linear(h, w_qkv, b_qkv)
            q, k, v = _vision_qkv_split(qkv, H, hd)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(bsz, nv, dim)
            attn_proj = F.linear(
                a,
                at.out_proj.weight.to(a.dtype),
                at.out_proj.bias.to(a.dtype) if at.out_proj.bias is not None else None,
            )
            h_mid = hidden + attn_proj
            h2 = _ln(h_mid, ly.layer_norm2.weight, ly.layer_norm2.bias, eps)
            fc1_out = F.linear(
                h2,
                ly.mlp.fc1.weight.to(h2.dtype),
                ly.mlp.fc1.bias.to(h2.dtype) if ly.mlp.fc1.bias is not None else None,
            )
            fc1_act = act_fn(fc1_out)
            mlp_out = F.linear(
                fc1_act,
                ly.mlp.fc2.weight.to(fc1_act.dtype),
                ly.mlp.fc2.bias.to(fc1_act.dtype) if ly.mlp.fc2.bias is not None else None,
            )
            return h_mid + mlp_out

        use_tpu_per_layer = (
            _IS_TPU
            and self.training
            and torch.is_grad_enabled()
            and is_gelu_tanh
            and os.environ.get("HAYAI_TPU_PER_LAYER", "1") == "1"
        )
        use_compiled_vit = (
            (not use_tpu_per_layer)
            and (not use_ckpt)
            and self.training
            and torch.is_grad_enabled()
            and is_gelu_tanh
            and os.environ.get("HAYAI_COMPILE_BLOCKS", "1") == "1"
        )
        states = [x]
        for ly in vm.encoder.layers:
            if use_tpu_per_layer:
                at = ly.self_attn
                vit_fn = _get_tpu_vit_layer_fn(H, hd, eps)
                x = vit_fn(
                    x, attn_mask,
                    ly.layer_norm1.weight, ly.layer_norm1.bias,
                    at.q_proj.weight, at.k_proj.weight, at.v_proj.weight,
                    at.q_proj.bias, at.k_proj.bias, at.v_proj.bias,
                    at.out_proj.weight, at.out_proj.bias,
                    ly.layer_norm2.weight, ly.layer_norm2.bias,
                    ly.mlp.fc1.weight, ly.mlp.fc1.bias,
                    ly.mlp.fc2.weight, ly.mlp.fc2.bias,
                )
            elif use_ckpt:
                x = torch.utils.checkpoint.checkpoint(
                    partial(_run_layer, ly), x, attn_mask,
                    use_reentrant=False, preserve_rng_state=False,
                )
            elif use_compiled_vit:
                at = ly.self_attn
                x = _vit_layer_compiled(
                    x, attn_mask, H, hd, eps,
                    ly.layer_norm1.weight, ly.layer_norm1.bias,
                    at.q_proj.weight, at.k_proj.weight, at.v_proj.weight,
                    at.q_proj.bias, at.k_proj.bias, at.v_proj.bias,
                    at.out_proj.weight, at.out_proj.bias,
                    ly.layer_norm2.weight, ly.layer_norm2.bias,
                    ly.mlp.fc1.weight, ly.mlp.fc1.bias,
                    ly.mlp.fc2.weight, ly.mlp.fc2.bias,
                )
            else:
                x = _run_layer(ly, x, attn_mask)
            states.append(x)

        states[-1] = _ln(x, vm.post_layernorm.weight, vm.post_layernorm.bias, eps)
        return states

    def forward(self, pixel_values: torch.Tensor, pixel_attention_mask: torch.Tensor,
                spatial_shapes: torch.Tensor, text_token_ids: torch.Tensor,
                return_ids: bool = False, valid_mask: Optional[torch.Tensor] = None,
                ids_mask: Optional[torch.Tensor] = None,
                ss_list: Optional[List[Tuple[int, int]]] = None,
                valid_idx: Optional[torch.Tensor] = None,
                ids_sub_idx: Optional[torch.Tensor] = None,
                ocr_labels: Optional[torch.Tensor] = None,
                label_smoothing: float = 0.01,
                pos_weights: Optional[torch.Tensor] = None,
                m_vision: Optional[int] = None,
                use_vis_ckpt: Optional[bool] = None):
        vis_states = self._forward_vision_train(
            pixel_values, pixel_attention_mask, spatial_shapes,
            ss_list=ss_list, pos_weights=pos_weights, use_vis_ckpt=use_vis_ckpt
        )
        return self.decoder(
            vis_states, spatial_shapes, text_token_ids,
            return_ids=return_ids, valid_mask=valid_mask, ids_mask=ids_mask,
            ss_list=ss_list, valid_idx=valid_idx, ids_sub_idx=ids_sub_idx,
            ocr_labels=ocr_labels, label_smoothing=label_smoothing, m_vision=m_vision
        )

    @torch.no_grad()
    def _reference_generate(self, pixel_values, pixel_attention_mask, spatial_shapes,
                            bos, eos, pad, max_new, device):
        dt_ = device.type
        amp = _default_dtype(device)
        ctx = (torch.autocast(device_type=dt_, dtype=amp, enabled=(amp != torch.float32))
               if dt_ in ("cpu", "cuda", "tpu") else contextlib.nullcontext())
        dec = self.decoder
        t_offset = float(getattr(dec, "text_rope_offset", TEXT_ROPE_OFFSET))
        b = pixel_values.size(0)
        with ctx:
            vis_states = self._forward_vision_train(pixel_values, pixel_attention_mask, spatial_shapes)
            vis_emb, new_shapes, _, patch_idx = dec.projector(
                vis_states, spatial_shapes, return_patch_indices=True
            )
            m = vis_emb.size(1)
            depth_res = (
                dec.depth_fusion(vis_states[:-1], target_len=m, out_dtype=vis_emb.dtype, patch_indices=patch_idx)
                if getattr(dec, "depth_fusion", None) is not None and isinstance(vis_states, (list, tuple))
                else None
            )
            vis_lens = new_shapes[:, 0] * new_shapes[:, 1]
            bos_t = torch.full((b, 1), bos, dtype=torch.long, device=device)
            x = torch.cat([vis_emb, dec.token_embeddings(bos_t).to(vis_emb.dtype)], dim=1)
            mask = dec.generate_block_causal_mask(m, 1, device, vis_lens)
            cos, sin = compute_batch_2d_mrope_freqs(
                new_shapes, m, 1, d_head=64, device=device, text_offset=t_offset, dtype=x.dtype
            )

            a0 = getattr(dec.layers[0], "_orig_mod", dec.layers[0]).attn
            total = m + max_new + 1
            cache = {i: (torch.zeros(b, a0.h_kv, total, a0.d_head, dtype=x.dtype, device=device),
                         torch.zeros(b, a0.h_kv, total, a0.d_head, dtype=x.dtype, device=device))
                     for i in range(len(dec.layers))}
            n_layers = len(dec.layers)
            for i, layer in enumerate(dec.layers):
                if depth_res is not None:
                    x = torch.cat([x[:, :m] + depth_res[i].to(x.dtype), x[:, m:]], dim=1)
                is_last = i == n_layers - 1
                x = layer(x, mask=mask, cos_sin=(cos, sin), kv_cache=cache, layer_idx=i,
                          cache_seqlens=0, q_offset=m if is_last else 0)
            seqlen = m + 1
            nxt = dec.output_head(dec.final_norm(x[:, -1:]))[:, -1].argmax(-1)

            out = torch.full((b, max_new + 1), pad, dtype=torch.long, device=device)
            out[:, 0] = bos
            out[:, 1] = nxt
            unfinished = (nxt != eos) & (nxt != pad)

            freqs = _inv_freq(32, 10000.0, str(device), torch.is_inference_mode_enabled())
            t = torch.arange(max_new + 1, device=device, dtype=torch.float32) + t_offset
            ang = torch.outer(t, freqs)
            ang = torch.cat([ang, ang], dim=-1)
            cos_t, sin_t = ang.cos(), ang.sin()
            key_valid = torch.cat([torch.arange(m, device=device)[None] < vis_lens[:, None],
                                   torch.ones((b, max_new + 1), dtype=torch.bool, device=device)], dim=1)

            for step in range(1, max_new):
                if not bool(unfinished.any()):
                    break
                xs = dec.token_embeddings(nxt.unsqueeze(1))
                cs, sn = cos_t[step].view(1, 1, -1), sin_t[step].view(1, 1, -1)
                smask = key_valid[:, None, None, :seqlen + 1]
                for i, layer in enumerate(dec.layers):
                    xs = layer(xs, mask=smask, cos_sin=(cs, sn), kv_cache=cache, layer_idx=i, cache_seqlens=seqlen)
                seqlen += 1
                nxt = dec.output_head(dec.final_norm(xs))[:, -1].argmax(-1).masked_fill(~unfinished, pad)
                out[:, step + 1] = nxt
                unfinished = unfinished & (nxt != eos) & (nxt != pad)
        return out.cpu()

    @torch.no_grad()
    def generate(self, pixel_values, pixel_attention_mask, spatial_shapes, tokenizer,
                 max_new_tokens: int = 128, num_beams: int = 1, repetition_penalty: float = 1.00,
                 dtype: torch.dtype = None, use_cuda_graph: bool = True, fast_engine: bool = None) -> list:
        if hasattr(tokenizer, "tokenizer"):
            tokenizer = tokenizer.tokenizer
        device = pixel_values.device
        if dtype is None:
            dtype = _default_dtype(device)

        bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 1
        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 2
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

        if fast_engine is None:
            fast_engine = not _is_quantized(self)
        failed = self.__dict__.setdefault("_failed_dtypes", set())
        attempts = []
        if fast_engine:
            attempts.append((dtype, use_cuda_graph))
            if dtype != torch.float32:
                attempts.append((torch.float32, False))

        out = None
        for dt, want_graph in attempts:
            if dt in failed:
                continue
            try:
                with torch.inference_mode(), _no_autocast(device.type):
                    eng = self._engines.get(dt)
                    if eng is None or eng.device != device:
                        eng = self._engines[dt] = _FastEngine(self, dt)
                    graph = want_graph and device.type == "cuda" and max_new_tokens >= 4
                    out = eng.run(pixel_values, pixel_attention_mask, spatial_shapes,
                                  bos_id, eos_id, pad_id, max_new_tokens, graph)
                break
            except Exception as e:
                if _is_oom(e):
                    raise
                failed.add(dt)
                fr = traceback.extract_tb(e.__traceback__)[-1]
                warnings.warn(f"Fast generation path failed in {dt} ({type(e).__name__}: {str(e)[:200]}) "
                              f"at {os.path.basename(fr.filename)}:{fr.lineno}; falling back.")
        if out is None:
            out = self._reference_generate(pixel_values, pixel_attention_mask, spatial_shapes,
                                           bos_id, eos_id, pad_id, max_new_tokens, device)

        results = []
        for seq in out.tolist():
            clean = [t for t in seq[1:] if t not in (eos_id, pad_id)]
            results.append(tokenizer.decode(clean, skip_special_tokens=True))
        return results

    @torch.no_grad()
    def ocr(
        self,
        images,
        processor,
        max_new_tokens: int = 128,
        max_patches: Optional[Union[int, str]] = "auto",
        use_cuda_graph: bool = True,
        dtype: Optional[torch.dtype] = None,
        batch_size: Optional[int] = None,
        escalate: bool = False,
    ) -> Union[str, List[str]]:
        single = not isinstance(images, (list, tuple))
        img_list = [images] if single else list(images)
        dev = next(self.parameters()).device
        dt = dtype if dtype is not None else _default_dtype(dev)
        tok = getattr(processor, "tokenizer", processor)
        ip = getattr(processor, "image_processor", processor)

        if (
            not single
            and max_patches == "auto"
            and batch_size is not None
            and len(img_list) > batch_size
            and hasattr(ip, "plan_batches")
        ):
            results = [""] * len(img_list)
            planned = ip.plan_batches(img_list, batch_size=batch_size)
            esc_384 = []

            for mp, idxs, b_imgs in planned:
                batch = processor(images=b_imgs, max_patches=mp, device=dev, dtype=dt)
                valid_indices = batch["valid_indices"]
                if not valid_indices:
                    continue
                raw_preds = self.generate(
                    batch["pixel_values"],
                    batch["pixel_attention_mask"],
                    batch["spatial_shapes"],
                    tokenizer=tok,
                    max_new_tokens=max_new_tokens,
                    dtype=dt,
                    use_cuda_graph=use_cuda_graph,
                )
                for j, v_idx in enumerate(valid_indices):
                    orig_idx = idxs[v_idx]
                    pred = raw_preds[j]
                    results[orig_idx] = pred
                    if escalate and mp < 384 and hasattr(ip, "check_escalation"):
                        esc = ip.check_escalation(img_list[orig_idx], pred, mp, max_new_tokens=max_new_tokens)
                        if esc is not None:
                            esc_384.append((orig_idx, esc[1], esc[2]))

            if esc_384:
                esc_384.sort(key=lambda x: (x[1], x[2]))
                for start in range(0, len(esc_384), batch_size):
                    chunk = esc_384[start : start + batch_size]
                    idxs = [c[0] for c in chunk]
                    batch = processor(images=[img_list[i] for i in idxs], max_patches=384, device=dev, dtype=dt)
                    valid_indices = batch["valid_indices"]
                    if not valid_indices:
                        continue
                    raw_preds = self.generate(
                        batch["pixel_values"],
                        batch["pixel_attention_mask"],
                        batch["spatial_shapes"],
                        tokenizer=tok,
                        max_new_tokens=max_new_tokens,
                        dtype=dt,
                        use_cuda_graph=use_cuda_graph,
                    )
                    for j, v_idx in enumerate(valid_indices):
                        results[idxs[v_idx]] = raw_preds[j]
            return results

        batch = processor(images=img_list, max_patches=max_patches, device=dev, dtype=dt)
        valid_indices = batch["valid_indices"]
        if not valid_indices:
            return "" if single else [""] * len(img_list)

        raw_preds = self.generate(
            batch["pixel_values"],
            batch["pixel_attention_mask"],
            batch["spatial_shapes"],
            tokenizer=tok,
            max_new_tokens=max_new_tokens,
            dtype=dt,
            use_cuda_graph=use_cuda_graph,
        )

        results = [""] * len(img_list)
        for j, orig_idx in enumerate(valid_indices):
            results[orig_idx] = raw_preds[j]
        return results[0] if single else results
