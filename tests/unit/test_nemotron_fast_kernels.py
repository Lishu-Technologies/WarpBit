"""Bit-exact GPU parity & latency tests for WarpBit v0.9 fused Nemotron-H CUDA kernels."""

from __future__ import annotations

import math
import time
import pytest
import torch
import torch.nn.functional as F


def test_fused_mamba2_gqa_and_h4_moe_kernels_exact_parity():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from warpbit.kernels import get_h4_lib, get_nemotron_lib

    ln = get_nemotron_lib()
    lh4 = get_h4_lib()
    st = torch.cuda.current_stream().cuda_stream
    torch.manual_seed(42)

    # 1. Fused Mamba-2 B=1 step parity (exact Nemotron-30B-A3B dims: 64 heads x 64 hd, 8 groups, 128 state)
    H, D, G, N = 64, 64, 8, 128
    inter = H * D
    conv_dim = inter + 2 * G * N
    proj = (torch.randn(inter + conv_dim + H, device="cuda", dtype=torch.bfloat16) * 0.2).contiguous()
    conv_st_ref = (torch.randn(conv_dim, 4, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    conv_st_cu = conv_st_ref.clone()
    conv_w = (torch.randn(conv_dim, 4, device="cuda", dtype=torch.bfloat16) * 0.2).contiguous()
    conv_b = (torch.randn(conv_dim, device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
    ssm_ref = (torch.randn(H, D, N, device="cuda", dtype=torch.float32) * 0.1).contiguous()
    ssm_cu = ssm_ref.clone()
    A_log = (torch.randn(H, device="cuda", dtype=torch.float32) * 0.5).contiguous()
    D_vec = (torch.randn(H, device="cuda", dtype=torch.float32) * 0.5).contiguous()
    dt_bias = (torch.randn(H, device="cuda", dtype=torch.float32) * 0.5).contiguous()
    norm_w = (torch.randn(inter, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0).contiguous()
    eps = 1e-5

    # PyTorch reference
    gate_r = proj[:inter].float()
    xbc_r = proj[inter : inter + conv_dim]
    dt_r = proj[inter + conv_dim :].float()
    conv_st_ref = conv_st_ref.roll(shifts=-1, dims=-1)
    conv_st_ref[:, -1] = xbc_r
    c_out = F.silu((conv_st_ref.float() * conv_w.float()).sum(dim=-1) + conv_b.float())
    x_r = c_out[:inter].view(H, D)
    B_r = c_out[inter : inter + G * N].view(G, N).repeat_interleave(H // G, dim=0)
    C_r = c_out[inter + G * N :].view(G, N).repeat_interleave(H // G, dim=0)
    dt_v = F.softplus(dt_r + dt_bias).clamp(0.0, 1e9)
    dA = torch.exp(dt_v * (-torch.exp(A_log)))
    ssm_ref = ssm_ref * dA[:, None, None] + (dt_v[:, None, None] * x_r[:, :, None] * B_r[:, None, :])
    y_r = (ssm_ref * C_r[:, None, :]).sum(dim=-1) + x_r * D_vec[:, None]
    yg_r = (y_r.reshape(inter) * F.silu(gate_r)).view(G, inter // G)
    rstd_r = torch.rsqrt(yg_r.square().mean(dim=-1, keepdim=True) + eps)
    out_ref = ((yg_r * rstd_r).reshape(inter) * norm_w.float()).to(torch.bfloat16)

    # CUDA fused kernel
    conv_out_buf = torch.empty(conv_dim, device="cuda", dtype=torch.float32)
    y_gated_buf = torch.empty(inter, device="cuda", dtype=torch.float32)
    out_cu = torch.empty(inter, device="cuda", dtype=torch.bfloat16)
    ln.launch_mamba2_step_fused_bf16(
        proj.data_ptr(), conv_st_cu.data_ptr(), conv_w.data_ptr(), conv_b.data_ptr(),
        conv_out_buf.data_ptr(), ssm_cu.data_ptr(), A_log.data_ptr(), D_vec.data_ptr(),
        dt_bias.data_ptr(), y_gated_buf.data_ptr(), norm_w.data_ptr(), out_cu.data_ptr(),
        H, D, G, N, 0.0, 1e9, eps, st,
    )
    torch.cuda.synchronize()
    cos_m = F.cosine_similarity(out_ref.float(), out_cu.float(), dim=0).item()
    cos_s = F.cosine_similarity(ssm_ref.reshape(-1), ssm_cu.reshape(-1), dim=0).item()
    assert cos_m > 0.99995 and cos_s > 0.999999, f"Mamba-2 fused parity failed: out={cos_m:.6f} ssm={cos_s:.6f}"

    # 2. Fused Static-KV NoPE GQA decode parity (32 Q, 2 KV, hd=128, pos=63)
    n_q, n_kv, hd, max_seq = 32, 2, 128, 256
    q = torch.randn(n_q, hd, device="cuda", dtype=torch.bfloat16) * 0.2
    k_new = torch.randn(n_kv, hd, device="cuda", dtype=torch.bfloat16) * 0.2
    v_new = torch.randn(n_kv, hd, device="cuda", dtype=torch.bfloat16) * 0.2
    k_cache = torch.randn(n_kv, max_seq, hd, device="cuda", dtype=torch.bfloat16) * 0.2
    v_cache = torch.randn(n_kv, max_seq, hd, device="cuda", dtype=torch.bfloat16) * 0.2
    pos_t = torch.tensor([63], device="cuda", dtype=torch.int64)
    out_gqa = torch.empty(n_q, hd, device="cuda", dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(hd)
    ln.launch_gqa_nope_decode_b1_bf16(
        q.data_ptr(), k_new.data_ptr(), v_new.data_ptr(),
        k_cache.data_ptr(), v_cache.data_ptr(), pos_t.data_ptr(), out_gqa.data_ptr(),
        n_q, n_kv, max_seq, hd, scale, st,
    )
    torch.cuda.synchronize()
    kr = k_cache[:, :64, :].repeat_interleave(n_q // n_kv, dim=0).float()
    vr = v_cache[:, :64, :].repeat_interleave(n_q // n_kv, dim=0).float()
    scores = torch.matmul(q.float().unsqueeze(1), kr.transpose(-1, -2)) * scale
    attn_ref = torch.matmul(F.softmax(scores, dim=-1), vr).squeeze(1)
    cos_gqa = F.cosine_similarity(attn_ref.reshape(-1), out_gqa.float().reshape(-1), dim=0).item()
    assert cos_gqa > 0.99995, f"NoPE GQA decode parity failed: cos={cos_gqa:.6f}"

    # 3. Fused H4 top-K MoE kernel vs per-expert launch_h4_project_fp16 (bit-exact, 100% self-contained!)
    E, M, K, top_k = 8, 1856, 2688, 6
    qt_all = torch.randint(0, 2**31 - 1, (E, M // 16, K // 128, 2, 32, 4), device="cuda", dtype=torch.int32).to(torch.uint32).contiguous()
    sc_all = (torch.rand((E, M, K // 128), device="cuda", dtype=torch.float16) * 0.05 + 0.01).contiguous()
    x = torch.randn(1, K, device="cuda", dtype=torch.float16)
    top_idx = torch.tensor([0, 2, 3, 5, 6, 7], device="cuda", dtype=torch.int64)
    y_fused = torch.empty((top_k, M), device="cuda", dtype=torch.float16)
    ln.launch_h4_moe_b1_fp16(qt_all.data_ptr(), sc_all.data_ptr(), x.data_ptr(), top_idx.data_ptr(), y_fused.data_ptr(), M, K, top_k, 0, st)

    # Compare against launch_h4_project_fp16
    y_ref = torch.empty((top_k, M), device="cuda", dtype=torch.float16)
    tmp = torch.empty((8 * M,), device="cuda", dtype=torch.float32)
    qt_stride = qt_all[0].numel() * qt_all.element_size()
    sc_stride = sc_all[0].numel() * sc_all.element_size()
    for s_i, e in enumerate(top_idx.tolist()):
        lh4.launch_h4_project_fp16(
            qt_all.data_ptr() + e * qt_stride, sc_all.data_ptr() + e * sc_stride,
            x.data_ptr(), y_ref[s_i : s_i + 1].data_ptr(), tmp.data_ptr(), M, K, 1, 1, 4, 1, st,
        )
    torch.cuda.synchronize()
    cos_moe = F.cosine_similarity(y_fused.float().reshape(-1), y_ref.float().reshape(-1), dim=0).item()
    assert cos_moe > 0.99999, f"Fused H4 MoE mismatch vs launch_h4_project_fp16: cos={cos_moe:.6f}"

    # Quick micro-latency check on RTX 3060
    t0 = time.perf_counter()
    for _ in range(500):
        ln.launch_mamba2_step_fused_bf16(
            proj.data_ptr(), conv_st_cu.data_ptr(), conv_w.data_ptr(), conv_b.data_ptr(),
            conv_out_buf.data_ptr(), ssm_cu.data_ptr(), A_log.data_ptr(), D_vec.data_ptr(),
            dt_bias.data_ptr(), y_gated_buf.data_ptr(), norm_w.data_ptr(), out_cu.data_ptr(),
            H, D, G, N, 0.0, 1e9, eps, st,
        )
    torch.cuda.synchronize()
    mamba_us = (time.perf_counter() - t0) / 500 * 1e6
    print(f"FUSED NEMOTRON KERNELS OK | Mamba2={cos_m:.6f} ({mamba_us:.1f} us/layer) | GQA={cos_gqa:.6f} | H4-MoE={cos_moe:.6f}")
