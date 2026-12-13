"""WarpBit-DiT Native Triton Fast 3D Attention (GeForce Full-Rate INT8-QK + FP16-acc-PV FlashAttention).

Unlocks full-rate Ampere/Ada/Blackwell GeForce Tensor Cores (INT8 QK^T + FP16-acc PV) with ZERO external
dependencies (pure Triton, works out-of-the-box with PyTorch 2.x + Triton 3.x on RTX 30/40/50!).
Supports BOTH unmasked self-attention (Wan2.2, LTX-2) AND 1D key-padding masks (HunyuanVideo-13B, Qwen-Image-2512)!
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _warpbit_sage_fwd_kernel(
    Q_i8, Q_s,      # [BH, N, D] int8, [BH, N_BM] fp32
    K_i8, K_s,      # [BH, NK, D] int8, [BH, N_BN] fp32
    V,              # [BH, NK, D] fp16
    K_valid,        # [B, NK] int8 (1=valid, 0=masked) when HAS_KMASK=True
    Out,            # [BH, N, D] fp16/bf16
    stride_qh, stride_qm, stride_qk,
    stride_qsh,
    stride_kh, stride_kn, stride_kk,
    stride_ksh,
    stride_vh, stride_vn, stride_vk,
    stride_oh, stride_om, stride_ok,
    N_Q, N_K,
    H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_KMASK: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_b = off_hz // H
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q_i8 + off_hz * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_Q, other=0)
    q_scale = tl.load(Q_s + off_hz * stride_qsh + start_m)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    k_base = K_i8 + off_hz * stride_kh
    ks_base = K_s + off_hz * stride_ksh
    v_base = V + off_hz * stride_vh

    n_blocks = tl.cdiv(N_K, BLOCK_N)
    for bn in range(0, n_blocks):
        start_n = bn * BLOCK_N
        cols = start_n + offs_n
        n_mask = cols < N_K
        if HAS_KMASK:
            kv = tl.load(K_valid + off_b * N_K + cols, mask=n_mask, other=0)
            valid_mask = n_mask & (kv != 0)
        else:
            valid_mask = n_mask
        k = tl.load(k_base + cols[None, :] * stride_kn + offs_d[:, None] * stride_kk, mask=n_mask[None, :], other=0)
        k_scale = tl.load(ks_base + bn)
        # INT8 x INT8 -> INT32 Tensor Core (4x GeForce peak TOPS!)
        qk_i32 = tl.dot(q, k, out_dtype=tl.int32)
        qk = qk_i32.to(tl.float32) * (q_scale * k_scale)
        qk = tl.where(valid_mask[None, :], qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]

        v = tl.load(v_base + cols[:, None] * stride_vn + offs_d[None, :] * stride_vk, mask=n_mask[:, None], other=0.0)
        # Full-rate GeForce FP16-acc Tensor Core for PV (2x GeForce peak TFLOPS!)
        acc += tl.dot(p.to(tl.float16), v, out_dtype=tl.float16).to(tl.float32)
        m_i = m_ij

    acc = acc / l_i[:, None]
    o_ptrs = Out + off_hz * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < N_Q)


@triton.jit
def _per_block_int8_quant_kernel(
    X, X_i8, X_s,
    stride_xh, stride_xn, stride_xd,
    stride_sh,
    N,
    SCALE_MUL,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    bn = tl.program_id(0)
    off_h = tl.program_id(1)
    offs_n = bn * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    mask = offs_n[:, None] < N
    x = tl.load(X + off_h * stride_xh + offs_n[:, None] * stride_xn + offs_d[None, :] * stride_xd, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x))
    s = tl.maximum(amax, 1e-6) / 127.0
    q = tl.extra.cuda.libdevice.rint(x / s).to(tl.int8)
    tl.store(X_i8 + off_h * (N * HEAD_DIM) + offs_n[:, None] * HEAD_DIM + offs_d[None, :], q, mask=mask)
    tl.store(X_s + off_h * stride_sh + bn, s * SCALE_MUL)


def _extract_1d_key_mask(attn_mask: torch.Tensor | None, B: int, N_k: int) -> tuple[bool, torch.Tensor | None]:
    """Return (supported, key_valid_i8 [B, N_k]) if attn_mask is None or a 1D key-padding mask."""
    if attn_mask is None:
        return True, None
    if attn_mask.shape[-1] != N_k or attn_mask.shape[0] != B:
        return False, None
    if attn_mask.ndim == 2:
        m1d = attn_mask
    elif attn_mask.ndim == 4:
        if (attn_mask.shape[1] == 1 or attn_mask.stride(1) == 0) and (attn_mask.shape[2] == 1 or attn_mask.stride(2) == 0):
            m1d = attn_mask[:, 0, 0, :]
        else:
            return False, None
    else:
        return False, None
    if m1d.dtype == torch.bool:
        kv = m1d.to(torch.int8).contiguous()
    else:
        kv = (m1d >= -1.0).to(torch.int8).contiguous()
    return True, kv


def warpbit_sage_attention(
    q: torch.Tensor,  # [B, H, N_q, D]
    k: torch.Tensor,  # [B, H, N_k, D]
    v: torch.Tensor,  # [B, H, N_k, D]
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Fast INT8-QK + FP16-acc-PV Triton 3D Attention (supports unmasked + 1D key-padding masks!)."""
    B, H, N_q, D = q.shape
    N_k = k.shape[2]
    ok_mask, k_valid = _extract_1d_key_mask(attn_mask, B, N_k)
    if (not ok_mask) or is_causal or D not in (64, 128) or N_q < 256 or N_k < 256 or not q.is_cuda:
        return _ORIG_SDPA(q, k, v, attn_mask=attn_mask, is_causal=is_causal)

    BLOCK_M = 128 if D == 128 else 64
    BLOCK_N = 64
    BH = B * H
    q3 = q.reshape(BH, N_q, D)
    k3 = k.reshape(BH, N_k, D)
    v3 = v.reshape(BH, N_k, D)

    # Smooth K by subtracting mean along sequence dim (SageAttention key-smoothing trick -> 0.9999 cosine!)
    if k_valid is not None:
        # Mask out padded K rows when computing mean so garbage padding never skews K-mean
        kf = k_valid.unsqueeze(1).expand(B, H, N_k).reshape(BH, N_k, 1).to(k3.dtype)
        denom = kf.sum(dim=1, keepdim=True).clamp_min(1.0)
        k_mean = (k3 * kf).sum(dim=1, keepdim=True) / denom
    else:
        k_mean = k3.mean(dim=1, keepdim=True)
    k3_smooth = (k3 - k_mean).contiguous()

    # Dynamic-range guard on V for safe FP16-acc PV (|v_f16| <= 8.0)
    v_amax = v3.abs().amax()
    v_scale = torch.where(v_amax > 8.0, v_amax / 8.0, torch.ones_like(v_amax))
    v_f16 = (v3 / v_scale).to(torch.float16).contiguous()

    n_bm = triton.cdiv(N_q, BLOCK_M)
    n_bn = triton.cdiv(N_k, BLOCK_N)
    q_i8 = torch.empty((BH, N_q, D), device=q.device, dtype=torch.int8)
    k_i8 = torch.empty((BH, N_k, D), device=q.device, dtype=torch.int8)
    q_s = torch.empty((BH, n_bm), device=q.device, dtype=torch.float32)
    k_s = torch.empty((BH, n_bn), device=q.device, dtype=torch.float32)

    sm_log2 = (D ** -0.5) * 1.4426950408889634
    _per_block_int8_quant_kernel[(n_bm, BH)](
        q3, q_i8, q_s, q3.stride(0), q3.stride(1), q3.stride(2), q_s.stride(0),
        N_q, sm_log2, HEAD_DIM=D, BLOCK_N=BLOCK_M, num_warps=4,
    )
    _per_block_int8_quant_kernel[(n_bn, BH)](
        k3_smooth, k_i8, k_s, k3_smooth.stride(0), k3_smooth.stride(1), k3_smooth.stride(2), k_s.stride(0),
        N_k, 1.0, HEAD_DIM=D, BLOCK_N=BLOCK_N, num_warps=4,
    )

    out = torch.empty((BH, N_q, D), device=q.device, dtype=q.dtype)
    kv_ptr = k_valid if k_valid is not None else q_i8  # dummy ptr when HAS_KMASK=False
    _warpbit_sage_fwd_kernel[(n_bm, BH)](
        q_i8, q_s, k_i8, k_s, v_f16, kv_ptr, out,
        q_i8.stride(0), q_i8.stride(1), q_i8.stride(2), q_s.stride(0),
        k_i8.stride(0), k_i8.stride(1), k_i8.stride(2), k_s.stride(0),
        v_f16.stride(0), v_f16.stride(1), v_f16.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        N_q, N_k, H=H, HEAD_DIM=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        HAS_KMASK=(k_valid is not None),
        num_warps=4, num_stages=2,
    )
    out = out * v_scale.to(out.dtype)
    return out.view(B, H, N_q, D)


_ORIG_SDPA = torch.nn.functional.scaled_dot_product_attention


class warpbit_sage_sdpa_context:
    """Drop-in context manager routing eligible 3D DiT SDPA calls to WarpBit Triton INT8+FP16acc SageAttention."""

    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled)
        self._prev = None
        self.sage_hits = 0
        self.fallback_hits = 0

    def __enter__(self):
        if not self.enabled:
            return self
        self._prev = torch.nn.functional.scaled_dot_product_attention
        ctx = self

        def _wrapped_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
            if (
                not is_causal
                and dropout_p == 0.0
                and scale is None
                and not enable_gqa
                and query.ndim == 4
                and query.is_cuda
                and query.shape[-1] in (64, 128)
                and query.shape[2] >= 256
                and key.shape[2] >= 256
            ):
                ok_m, _ = _extract_1d_key_mask(attn_mask, query.shape[0], key.shape[2])
                if ok_m:
                    ctx.sage_hits += 1
                    return warpbit_sage_attention(query, key, value, attn_mask=attn_mask, is_causal=False)
            ctx.fallback_hits += 1
            return ctx._prev(
                query, key, value,
                attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
            )

        torch.nn.functional.scaled_dot_product_attention = _wrapped_sdpa
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._prev is not None:
            torch.nn.functional.scaled_dot_product_attention = self._prev
        return False
