"""Triton Fused Gated DeltaNet (GDN) Recurrence + Depthwise Conv1d Shift Kernel for Qwen4-35B-A3B.

Zero intermediate PyTorch tensor ops (fuses split + L2-norm + GQA repeat + recurrence + history recording
directly from conv1d output into registers!).
  - T=1 (B=1 decode): 1 DRAM read + 1 DRAM write of [32, 128, 128] FP32 state per layer
  - T=2..5 (MTP spec verify): ALL T recurrence steps stay 100% in registers!
  - 100% CUDA-Graph capture safe!
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_conv1d_silu_shift_kernel(
    x_ptr,          # [T, D] bf16/fp16
    w_ptr,          # [D, 4] bf16/fp16
    state_ptr,      # [D, 4] bf16/fp16 (in-place updated!)
    hist_ptr,       # [MAX_T, D, 4] bf16/fp16
    out_ptr,        # [T, D] bf16/fp16
    D: tl.constexpr,
    T: tl.constexpr,
    BD: tl.constexpr,
    RECORD_HIST: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BD + tl.arange(0, BD)
    mask = offs < D

    w0 = tl.load(w_ptr + offs * 4 + 0, mask=mask).to(tl.float32)
    w1 = tl.load(w_ptr + offs * 4 + 1, mask=mask).to(tl.float32)
    w2 = tl.load(w_ptr + offs * 4 + 2, mask=mask).to(tl.float32)
    w3 = tl.load(w_ptr + offs * 4 + 3, mask=mask).to(tl.float32)

    s1 = tl.load(state_ptr + offs * 4 + 1, mask=mask).to(tl.float32)
    s2 = tl.load(state_ptr + offs * 4 + 2, mask=mask).to(tl.float32)
    s3 = tl.load(state_ptr + offs * 4 + 3, mask=mask).to(tl.float32)

    s0 = s1
    for t in tl.static_range(T):
        xt = tl.load(x_ptr + t * D + offs, mask=mask).to(tl.float32)
        s0 = s1
        s1 = s2
        s2 = s3
        s3 = xt
        acc = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3
        y = acc * tl.sigmoid(acc)
        tl.store(out_ptr + t * D + offs, y, mask=mask)
        if RECORD_HIST:
            hb = t * (D * 4) + offs * 4
            tl.store(hist_ptr + hb + 0, s0, mask=mask)
            tl.store(hist_ptr + hb + 1, s1, mask=mask)
            tl.store(hist_ptr + hb + 2, s2, mask=mask)
            tl.store(hist_ptr + hb + 3, s3, mask=mask)

    tl.store(state_ptr + offs * 4 + 0, s0, mask=mask)
    tl.store(state_ptr + offs * 4 + 1, s1, mask=mask)
    tl.store(state_ptr + offs * 4 + 2, s2, mask=mask)
    tl.store(state_ptr + offs * 4 + 3, s3, mask=mask)


@triton.jit
def _fused_gdn_recurrence_direct_kernel(
    qkv_ptr,        # [T, D] bf16/fp16 (direct output of conv1d!)
    a_ptr,          # [T, H] bf16/fp16
    b_ptr,          # [T, H] bf16/fp16
    A_log_ptr,      # [H] fp32
    dt_bias_ptr,    # [H] fp32/bf16
    rec_ptr,        # [H, K, V] fp32 (in-place updated!)
    hist_ptr,       # [MAX_T, H, K, V] fp32 (only written for t < T-1 or all t if RECORD_HIST)
    out_ptr,        # [T, H, V] bf16/fp16
    D: tl.constexpr,
    KEY_DIM: tl.constexpr,
    H: tl.constexpr,
    REP: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    T: tl.constexpr,
    BV: tl.constexpr,
    SCALE: tl.constexpr,
    RECORD_HIST: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_vb = tl.program_id(1)
    pid_kh = pid_h // REP

    offs_k = tl.arange(0, K)
    offs_v = pid_vb * BV + tl.arange(0, BV)

    a_neg_exp = -tl.exp(tl.load(A_log_ptr + pid_h).to(tl.float32))
    dt_b = tl.load(dt_bias_ptr + pid_h).to(tl.float32)

    rec_base = pid_h * (K * V) + offs_k[:, None] * V + offs_v[None, :]
    rec = tl.load(rec_ptr + rec_base)

    for t in tl.static_range(T):
        row_off = t * D
        q_raw = tl.load(qkv_ptr + row_off + pid_kh * K + offs_k).to(tl.float32)
        k_raw = tl.load(qkv_ptr + row_off + KEY_DIM + pid_kh * K + offs_k).to(tl.float32)
        v_t = tl.load(qkv_ptr + row_off + (2 * KEY_DIM) + pid_h * V + offs_v).to(tl.float32)

        # Exact L2 norm (eps=1e-6) + scale!
        q_t = q_raw * tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) + 1e-6) * SCALE
        k_t = k_raw * tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + 1e-6)

        a_val = tl.load(a_ptr + t * H + pid_h).to(tl.float32) + dt_b
        # Numerically stable softplus(x) = max(x, 0) + log1p(exp(-|x|))
        sp = tl.where(a_val > 20.0, a_val, tl.log(1.0 + tl.exp(a_val)))
        g_t = tl.exp(a_neg_exp * sp)
        b_t = tl.sigmoid(tl.load(b_ptr + t * H + pid_h).to(tl.float32))

        rec = rec * g_t
        kv_mem = tl.sum(rec * k_t[:, None], axis=0)
        delta = (v_t - kv_mem) * b_t
        rec = rec + k_t[:, None] * delta[None, :]
        o_t = tl.sum(rec * q_t[:, None], axis=0)
        tl.store(out_ptr + (t * H + pid_h) * V + offs_v, o_t)

        if RECORD_HIST:
            if t < T - 1:
                h_base = t * (H * K * V) + rec_base
                tl.store(hist_ptr + h_base, rec)

    tl.store(rec_ptr + rec_base, rec)


def fused_gdn_forward_triton(
    gdn_mod,
    hidden_states: torch.Tensor,  # [1, T, 2048]
    conv_state: torch.Tensor,     # [1, D, 4]
    conv_hist: torch.Tensor,      # [MAX_T, 1, D, 4]
    rec_state: torch.Tensor,      # [1, H, K, V] fp32
    rec_hist: torch.Tensor,       # [MAX_T, 1, H, K, V] fp32
    record_hist: bool = False,
) -> torch.Tensor:
    B, T, _ = hidden_states.shape
    mixed_qkv = gdn_mod.in_proj_qkv(hidden_states)  # [1, T, D]
    z = gdn_mod.in_proj_z(hidden_states)            # [1, T, H*V]
    b = gdn_mod.in_proj_b(hidden_states)            # [1, T, H]
    a = gdn_mod.in_proj_a(hidden_states)            # [1, T, H]

    D = mixed_qkv.shape[-1]
    H = gdn_mod.num_v_heads
    K = gdn_mod.head_k_dim
    V = gdn_mod.head_v_dim
    REP = H // gdn_mod.num_k_heads

    if not hasattr(gdn_mod, "_conv_w_contig"):
        gdn_mod._conv_w_contig = gdn_mod.conv1d.weight.squeeze(1).contiguous()

    qkv_out = torch.empty((T, D), device=hidden_states.device, dtype=hidden_states.dtype)
    BD = 256
    _fused_conv1d_silu_shift_kernel[(triton.cdiv(D, BD),)](
        mixed_qkv.reshape(T, D),
        gdn_mod._conv_w_contig,
        conv_state.view(D, 4),
        conv_hist.view(-1, D, 4),
        qkv_out,
        D=D, T=T, BD=BD, RECORD_HIST=record_hist,
    )

    core = torch.empty((T, H, V), device=hidden_states.device, dtype=hidden_states.dtype)
    BV = 32
    _fused_gdn_recurrence_direct_kernel[(H, V // BV)](
        qkv_out,
        a.reshape(T, H),
        b.reshape(T, H),
        gdn_mod.A_log,
        gdn_mod.dt_bias,
        rec_state.view(H, K, V),
        rec_hist.view(-1, H, K, V),
        core,
        D=D,
        KEY_DIM=gdn_mod.key_dim,
        H=H,
        REP=REP,
        K=K,
        V=V,
        T=T,
        BV=BV,
        SCALE=1.0 / (K ** 0.5),
        RECORD_HIST=record_hist,
        num_warps=4,
    )

    core = gdn_mod.norm(core.reshape(-1, V), z.reshape(-1, V)).view(B, T, -1)
    return gdn_mod.out_proj(core)
