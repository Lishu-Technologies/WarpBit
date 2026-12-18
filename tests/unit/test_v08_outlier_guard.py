"""Unit test & RTX 3060 GPU parity/latency benchmark for WarpBit v0.8 Zero-Data Outlier Guard."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F

from warpbit.v8_outlier_guard import (
    apply_outlier_residual_,
    get_v08_ext,
    select_salient_columns_zero_data,
    split_salient_columns,
    v08_effective_bits,
)


def test_cpu_selection_and_split():
    torch.manual_seed(0)
    W = torch.randn(128, 512)
    # Artificially make 5 columns have tiny weight norm (simulating high-activation outlier channels!)
    outlier_cols = [7, 42, 128, 300, 511]
    W[:, outlier_cols] *= 0.01

    idx = select_salient_columns_zero_data(W, frac=0.01)  # 5 cols
    assert idx.dtype == torch.int32
    assert idx.tolist() == outlier_cols, f"Expected {outlier_cols}, got {idx.tolist()}"

    w_res, w_sal, col_idx = split_salient_columns(W, frac=0.01, out_dtype=torch.float16)
    assert w_sal.shape == (128, 5)
    assert float(w_res[:, outlier_cols].abs().max().item()) == 0.0
    assert abs(v08_effective_bits(2.0, 4096, 0.01) - 2.1640625) < 1e-6

    x = torch.randn(2, 512, dtype=torch.float16)
    y = torch.zeros(2, 128, dtype=torch.float16)
    apply_outlier_residual_(y, x, w_sal, col_idx)
    ref = F.linear(x.index_select(1, col_idx.long()).float(), w_sal.float())
    assert (y.float() - ref).abs().max().item() < 1e-2

    # RMSNorm-aware gamma^2 / ||W||^2 selection check (200^2 = 40000 > 1/0.01^2 = 10000)
    gam = torch.ones(512)
    gam[[10, 20]] = 200.0
    idx_gam = select_salient_columns_zero_data(W, frac=0.01, norm_weight=gam)
    assert 10 in idx_gam.tolist() and 20 in idx_gam.tolist()
    print("[PASS] CPU v0.8 selection, RMSNorm-aware selection, split, bitrate, and residual fallback!")


def test_gpu_fused_parity_and_speed():
    if not torch.cuda.is_available():
        print("[SKIP] No CUDA/HIP GPU available")
        return

    dev = torch.device("cuda")
    ext = get_v08_ext()
    torch.manual_seed(42)

    # 1. Dense FP16 + BF16 parity
    for dt in (torch.float16, torch.bfloat16):
        M, K, B = 4096, 4096, 1
        W = torch.randn(M, K, device=dev, dtype=dt) * 0.02
        x = torch.randn(B, K, device=dev, dtype=dt)
        _, w_sal, col_idx = split_salient_columns(W, frac=0.01, out_dtype=dt)
        y_base = torch.randn(B, M, device=dev, dtype=dt)
        y_got = y_base.clone()
        ext.v08_outlier_residual_add_(y_got, x, w_sal, col_idx)
        y_ref = y_base.float() + F.linear(x.index_select(1, col_idx.long()).float(), w_sal.float())
        cos = float(F.cosine_similarity(y_got.float().flatten(), y_ref.flatten(), dim=0).item())
        max_err = float((y_got.float() - y_ref).abs().max().item())
        assert cos > 0.99999, f"Dense {dt} parity failed: cos={cos}"
        print(f"[PASS] GPU Dense {str(dt):14s} parity: cos={cos:.7f}, max_err={max_err:.5f}, k_sal={col_idx.numel()}")

    # 1b. Zero-leakage copy_and_mask_u16 check (exact 0.0 on col_idx, untouched elsewhere)
    from warpbit.kernels import get_v08_lib
    lv8 = get_v08_lib()
    x_src = torch.randn(3, 4096, device=dev, dtype=torch.float16)
    x_dst = torch.empty_like(x_src)
    c_test = torch.tensor([0, 7, 128, 2047, 4095], device=dev, dtype=torch.int32)
    lv8.launch_v08_copy_and_mask_u16(
        x_dst.data_ptr(), x_src.data_ptr(), c_test.data_ptr(), 3, 4096, 5, torch.cuda.current_stream().cuda_stream
    )
    torch.cuda.synchronize()
    assert float(x_dst[:, c_test.long()].abs().max().item()) == 0.0
    x_ref = x_src.clone()
    x_ref[:, c_test.long()] = 0.0
    assert torch.equal(x_dst, x_ref)
    print("[PASS] GPU Zero-Leakage copy_and_mask_u16 exact parity!")

    # 1c. Full-stack v0.8 Rand-Sign H_128 + ShortChain-16 (zero-shfl, per-row sc_row) parity
    from warpbit.kernels import get_f2_256s_lib, get_h4_lib
    from warpbit.v6.f2_fastreg import RandSignH128Rotation, VaultKey
    ld = get_f2_256s_lib()
    lh4 = get_h4_lib()
    vk = VaultKey.from_passphrase("warpbit-v8-unit-sc16", name="unit")
    dA, dB, dH = int(vk.digest[0]), int(vk.digest[1]), int(vk.digest[2])
    ld.f2_256s_set_vault_keys(
        (int(vk.c_phi[dA & 63]) & 0xFFFFFFFF) | 1,
        int(vk.c_phi[dB & 63]) & 0xFFFFFFFF,
        int(vk.c_phi[dH & 63]) & 0xFFFFFFFF,
        int(vk.c_phi[(dA ^ dB ^ dH) & 63]) & 0xFFFFFFFF,
    )
    st = torch.cuda.current_stream().cuda_stream
    W_sc = torch.randn(256, 512, device=dev, dtype=torch.float32) * 0.02
    rot = RandSignH128Rotation(device=dev)
    W_rot = rot.rotate_weight(W_sc).contiguous()
    rms_r = W_rot.square().mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
    w_s = (W_rot / rms_r * 9.2195444573).view(-1, 32).contiguous()
    w_hat = torch.empty_like(w_s)
    syms = torch.empty((w_s.size(0), 16), device=dev, dtype=torch.uint8)
    ld.launch_viterbi_256s_2b_sc16(w_s.data_ptr(), w_hat.data_ptr(), syms.data_ptr(), int(w_s.size(0)), st)
    w_h2 = w_hat.view(256, 512)
    sc_r = ((W_rot * w_h2).sum(dim=-1) / (w_h2 * w_h2).sum(dim=-1).clamp(min=1e-8)).to(torch.float16).contiguous()
    q4_sc = torch.empty((256 // 16, 512 // 256, 2, 32, 4), device=dev, dtype=torch.int32)
    ld.launch_pack_256s_2b(syms.data_ptr(), q4_sc.data_ptr(), 256, 512, st)
    w_dec = torch.empty((256, 512), device=dev, dtype=torch.float16)
    ld.launch_decode_256s_2b_sc16_rows(q4_sc.data_ptr(), sc_r.data_ptr(), w_dec.data_ptr(), 0, 256, 512, st)
    x_sc = torch.randn(1, 512, device=dev, dtype=torch.float16)
    x_sc_rot = torch.empty_like(x_sc)
    lh4.launch_h4_randh128_fp16(x_sc.data_ptr(), x_sc_rot.data_ptr(), 1, 512, st)
    y_sc = torch.empty((1, 256), device=dev, dtype=torch.float16)
    tmp_sc = torch.empty((4 * 256,), device=dev, dtype=torch.float32)
    ld.launch_f2_256s_2b_sc16_b1(q4_sc.data_ptr(), sc_r.data_ptr(), x_sc_rot.data_ptr(), y_sc.data_ptr(), tmp_sc.data_ptr(), 256, 512, 1, 62, st)
    torch.cuda.synchronize()
    cos_sc = float(F.cosine_similarity(y_sc.float().flatten(), F.linear(x_sc_rot, w_dec).float().flatten(), dim=0).item())
    assert cos_sc > 0.99999, f"ShortChain-16 GEMV parity failed: cos={cos_sc}"
    print(f"[PASS] GPU Rand-Sign H_128 + ShortChain-16 (zero-shfl, per-row sc_row) parity: cos={cos_sc:.7f}")

    # 2. 3D MoE FP16 parity (8 active experts out of 64)
    E, M, K, K_top = 64, 1536, 3072, 8
    k_sal = max(1, int(round(K * 0.01)))  # 31 cols
    w_sal_3d = torch.randn(E, M, k_sal, device=dev, dtype=torch.float16) * 0.02
    col_idx_2d = torch.randint(0, K, (E, k_sal), device=dev, dtype=torch.int32)
    topk_ids = torch.tensor([0, 7, 13, 21, 35, 42, 55, 63], device=dev, dtype=torch.int64)
    x_moe = torch.randn(1, K, device=dev, dtype=torch.float16)
    y_moe_base = torch.randn(K_top, M, device=dev, dtype=torch.float16)
    y_moe_got = y_moe_base.clone()
    ext.v08_moe_outlier_residual_add_(y_moe_got, x_moe, w_sal_3d, col_idx_2d, topk_ids, 0)
    y_moe_ref = y_moe_base.float().clone()
    for ki in range(K_top):
        e = int(topk_ids[ki].item())
        xs = x_moe[0].index_select(0, col_idx_2d[e].long()).float()
        y_moe_ref[ki] += torch.matmul(w_sal_3d[e].float(), xs)
    cos_moe = float(F.cosine_similarity(y_moe_got.float().flatten(), y_moe_ref.flatten(), dim=0).item())
    assert cos_moe > 0.99999, f"MoE parity failed: cos={cos_moe}"
    print(f"[PASS] GPU 3D MoE FP16 parity (64E top-8, k_sal={k_sal}): cos={cos_moe:.7f}")

    # 3. Latency micro-benchmark on real RTX 3060 silicon: Fused v0.8 kernel vs Unfused Eager PyTorch
    M, K = 4096, 4096
    W = torch.randn(M, K, device=dev, dtype=torch.float16) * 0.02
    x = torch.randn(1, K, device=dev, dtype=torch.float16)
    _, w_sal, col_idx = split_salient_columns(W, frac=0.01, out_dtype=torch.float16)
    y = torch.zeros(1, M, device=dev, dtype=torch.float16)

    for _ in range(100):
        ext.v08_outlier_residual_add_(y, x, w_sal, col_idx)
    torch.cuda.synchronize()
    iters = 2000
    t0 = time.perf_counter()
    for _ in range(iters):
        ext.v08_outlier_residual_add_(y, x, w_sal, col_idx)
    torch.cuda.synchronize()
    fused_us = (time.perf_counter() - t0) * 1e6 / iters

    idx_l = col_idx.long()
    for _ in range(100):
        y.add_(F.linear(x.index_select(1, idx_l), w_sal))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        y.add_(F.linear(x.index_select(1, idx_l), w_sal))
    torch.cuda.synchronize()
    eager_us = (time.perf_counter() - t0) * 1e6 / iters

    # MoE 1-launch residual latency (Qwen3.5-122B shape: M=2048, K=3072, top-8, k_sal=31)
    for _ in range(100):
        ext.v08_moe_outlier_residual_add_(y_moe_got, x_moe, w_sal_3d, col_idx_2d, topk_ids, 0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        ext.v08_moe_outlier_residual_add_(y_moe_got, x_moe, w_sal_3d, col_idx_2d, topk_ids, 0)
    torch.cuda.synchronize()
    moe_us = (time.perf_counter() - t0) * 1e6 / iters

    print(
        f"[BENCH {torch.cuda.get_device_name(0)}] Dense [4096,4096] 1% (k=41): "
        f"Fused v0.8 = {fused_us:.2f} us vs Eager = {eager_us:.2f} us ({eager_us/fused_us:.2f}x faster!) | "
        f"MoE 8-exp [1536,3072] 1% (k=31): {moe_us:.2f} us"
    )


if __name__ == "__main__":
    test_cpu_selection_and_split()
    test_gpu_fused_parity_and_speed()
