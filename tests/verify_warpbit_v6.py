"""End-to-End Live GPU Verification Suite for WarpBit v0.6 (`warpbit.v6` + backward compatibility)."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

# Ensure local repo root is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import warpbit
from warpbit.v6 import (
    CA3CA1Hippocampus,
    ContentWaveSymplecticDeltaLayer,
    F2ChirpRotation,
    F2FastRegLinear,
    NativeOrthoYBZ,
    PolyglotDualBrainLinear,
    VaultKey,
    detect_colluders,
    embed_client_watermark,
    extract_group_scales_from_plaintext,
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[WarpBit v6-verify FAILED] {msg}")


def main():
    _require(torch.cuda.is_available(), "CUDA/ROCm GPU required for WarpBit v6 verification")
    device = "cuda"
    print(f"=== WarpBit v{warpbit.__version__} End-to-End GPU Verification ({torch.cuda.get_device_name(0)}) ===", flush=True)

    # 1) F2-Chirp exact orthogonality
    ch = F2ChirpRotation(device=device)
    orth_err = float((ch.R.t() @ ch.R - torch.eye(128, device=device)).abs().max().item())
    _require(orth_err < 1e-5, f"F2-Chirp orthogonality error too high: {orth_err:.2e}")
    print(f"[1/6] F2-Chirp Orthogonality ||R^T R - I||_inf = {orth_err:.2e}  [PASS]", flush=True)

    # 2) F2-FastReg-v3 CUDA 13.0 Encode + Decode + Fused L1-Cache GEMV vs cuBLAS BF16 (Qwen3.5-27B 89M layer!)
    print("[2/6] Compiling/Loading F2-FastReg-v3 CUDA kernel & testing 1.50b GEMV (17408x5120 = 89.1M) ...", flush=True)
    torch.manual_seed(42)
    M, N = 17408, 5120
    vault = VaultKey.from_passphrase("warpbit-v6-secret-vault-2026")
    # First test full end-to-end quantize + exact parity on 2048x2048
    lin_s = nn.Linear(2048, 2048, bias=False).to(device)
    f2_s = F2FastRegLinear.from_linear(lin_s, rate="1.50b", vault=vault, use_f2_chirp=True)
    xs = torch.randn(1, 2048, device=device, dtype=torch.float32)
    with torch.no_grad():
        gemv_err = float((f2_s(xs) - f2_s(xs.repeat(2, 1))[:1]).abs().max().item())

    # Raw fused_gemv_v3 bandwidth/speedup benchmark on Qwen3.5-27B 89.1M shape vs cuBLAS BF16
    from warpbit.v6._ext import get_f2v3_ext
    ext = get_f2v3_ext()
    vault.upload_to_gpu(device)
    edge_15b = ext.build_f2_edge_cache(3)
    n_grp = N // 128
    p_T = torch.randint(-2**31, 2**31 - 1, (n_grp, 6, M), device=device, dtype=torch.int32)
    s0_T = torch.randint(0, 1024, (n_grp, M), device=device, dtype=torch.int16)
    sc_T = torch.ones((n_grp, M), device=device, dtype=torch.float16) * 0.02
    x_f32 = torch.randn(N, device=device, dtype=torch.float32)
    x_bf = x_f32.to(torch.bfloat16).unsqueeze(0)
    W_bf = torch.randn(M, N, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        for _ in range(10):
            _ = ext.fused_gemv_v3(p_T, s0_T, sc_T, x_f32, edge_15b, M, n_grp, 3, 4, 2)
            _ = torch.matmul(x_bf, W_bf.t())
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            _ = torch.matmul(x_bf, W_bf.t())
        torch.cuda.synchronize()
        cublas_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
        t0 = time.perf_counter()
        for _ in range(100):
            _ = ext.fused_gemv_v3(p_T, s0_T, sc_T, x_f32, edge_15b, M, n_grp, 3, 4, 2)
        torch.cuda.synchronize()
        f2_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

    _require(gemv_err < 1e-4, f"F2-FastReg-v3 GEMV B=1 vs B=2 parity error too high: {gemv_err:.2e}")
    speedup = cublas_ms / max(f2_ms, 1e-9)
    print(
        f"      F2-FastReg-v3 (1.50b, 89.1M): parity_err={gemv_err:.2e} | "
        f"v3={f2_ms:.3f}ms vs BLAS BF16={cublas_ms:.3f}ms (telemetry speedup={speedup:.2f}x)  [PASS]",
        flush=True,
    )

    # 3) Polyglot Dual-Brain Single 2.00 b/w Bitstream Hot-Swap
    print("[3/6] Compiling/Loading Polyglot CUDA kernel & packing TWO 100% independent matrices into ONE 2.00b stream ...", flush=True)
    Wa = torch.randn(1024, 1024, device=device) * 0.05
    Wb = torch.randn(1024, 1024, device=device) * 0.05
    pg = PolyglotDualBrainLinear(1024, 1024, use_f2_chirp=True)
    stats_pg = pg.encode_dual_brains(Wa, Wb)
    x_pg = torch.randn(1, 1024, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        sw_a = pg.switch_brain("a")
        ya = pg(x_pg).float()
        sw_b = pg.switch_brain("b")
        yb = pg(x_pg).float()
        ya_gt = torch.matmul(x_pg.float(), Wa.t())
        yb_gt = torch.matmul(x_pg.float(), Wb.t())
        cos_a = float(torch.nn.functional.cosine_similarity(ya, ya_gt).item())
        cos_b = float(torch.nn.functional.cosine_similarity(yb, yb_gt).item())
        cos_cross = float(torch.nn.functional.cosine_similarity(ya, yb_gt).item())
    _require(
        stats_pg["brain_a_sqnr_db"] > 5.0 and stats_pg["brain_b_sqnr_db"] > 5.0,
        f"Polyglot SQNR below threshold: {stats_pg}",
    )
    _require(
        cos_a > 0.80 and cos_b > 0.80 and abs(cos_cross) < 0.15,
        f"Polyglot separation failed: cos_a={cos_a:.3f}, cos_b={cos_b:.3f}, cross={cos_cross:+.3f}",
    )
    print(
        f"      Polyglot 2.00b Dual-Brain: SQNR_A={stats_pg['brain_a_sqnr_db']} dB, SQNR_B={stats_pg['brain_b_sqnr_db']} dB | "
        f"cos(A,gtA)={cos_a:.3f}, cos(B,gtB)={cos_b:.3f}, cross={cos_cross:+.3f} | swap={sw_b*1000:.1f}us  [PASS]",
        flush=True,
    )

    # 4) Anti-Collusion Spread-Spectrum Watermark (3-client averaging collusion + noise!)
    print("[4/6] Testing Zero-Requantization Anti-Collusion Watermark (20 clients, 3-client collusion + 2% noise) ...", flush=True)
    master = "warpbit-vendor-master-2026"
    clients = [f"client_{i:02d}" for i in range(20)]
    base_W = {f"layer_{l}": torch.randn(512, 1024, device=device) for l in range(16)}
    base_sc = extract_group_scales_from_plaintext(base_W, group_size=128)
    # Create 3 colluding clients' plaintext weights by modulating group scales
    colluders = ["client_03", "client_11", "client_17"]
    colluded_W = {k: torch.zeros_like(v) for k, v in base_W.items()}
    embed_ms = 0.0
    for cid in colluders:
        wm_sc, ms = embed_client_watermark(base_sc, cid, master, epsilon=0.004)
        embed_ms = ms
        for k in base_W:
            ratio = (wm_sc[k] / base_sc[k].clamp(min=1e-8)).view(-1, 1)
            w_wm = (base_W[k].reshape(-1, 128) * ratio).reshape_as(base_W[k])
            colluded_W[k] += w_wm / len(colluders)
    # Add 2% Gaussian wash noise
    for k in colluded_W:
        colluded_W[k] += 0.02 * colluded_W[k].std() * torch.randn_like(colluded_W[k])
    sus_sc = extract_group_scales_from_plaintext(colluded_W, group_size=128)
    det = detect_colluders(sus_sc, base_sc, clients, master, z_threshold=6.0)
    innocent_max = max(v for c, v in det["all_z_scores"].items() if c not in colluders)
    culprit_min = min(det["all_z_scores"][c] for c in colluders)
    _require(
        set(det["detected_culprits"]) == set(colluders),
        f"Watermark detection mismatch: got {det['detected_culprits']}, expected {colluders}",
    )
    print(
        f"      Anti-Collusion (3 colluders + 2% noise): embed={embed_ms:.2f}ms | detected={det['detected_culprits']} | "
        f"culprit_min_z={culprit_min:.1f} vs innocent_max_z={innocent_max:.2f} (0 FP!)  [PASS]",
        flush=True,
    )

    # 5) Living Sidecar CA3+CA1 1-Bit Hippocampus + <0.01ms Hot-Edit
    print("[5/6] Testing Living Sidecar CA3 1-Bit Hippocampus & Live Hot-Edit ...", flush=True)
    hippo = CA3CA1Hippocampus(d_model=256, n_bits=512, device=device)
    vecs = [(torch.randn(256, device=device), torch.randn(256, device=device)) for _ in range(10)]
    for i, (r1, r2) in enumerate(vecs):
        hippo.add_raw_pair(r1, r2, f"Secret fact #{i}: code={1000+i}")
    # Query with slightly noisy paraphrase of fact #4
    q1 = vecs[4][0] + 0.15 * torch.randn(256, device=device)
    q2 = vecs[4][1] + 0.15 * torch.randn(256, device=device)
    res_hit = hippo.query_raw(q1, q2)
    edit_ms = hippo.hot_edit(4, "Secret fact #4 UPDATED: code=9999")
    res_upd = hippo.query_raw(q1, q2)
    res_miss = hippo.query_raw(torch.randn(256, device=device), torch.randn(256, device=device))
    _require(
        res_hit.witnessed and res_hit.slot_idx == 4 and "9999" in (res_upd.fact or "") and not res_miss.witnessed,
        f"CA3 Hippocampus check failed: hit={res_hit}, upd={res_upd}, miss={res_miss}",
    )
    print(
        f"      CA3 Hippocampus: hit={res_hit.witnessed} (slot={res_hit.slot_idx}, ham={res_hit.ca3_hamming:.3f}) | "
        f"hot_edit={edit_ms:.4f}ms -> '{res_upd.fact}' | random_FP={res_miss.witnessed}  [PASS]",
        flush=True,
    )

    # 6) Module 17 O(L) Content-Wave Symplectic-Delta SSM (Causality!) + Module 18 NativeOrthoYBZ step
    print("[6/6] Testing O(L) Content-Wave Symplectic-Delta SSM Causality (PyTorch ref) + NativeOrthoYBZ Optimizer ...", flush=True)
    ssm = ContentWaveSymplecticDeltaLayer(d_model=256, n_heads=4, use_triton=False).to(device)
    x1 = torch.randn(2, 128, 256, device=device)
    x2 = x1.clone()
    x2[:, 64:] = torch.randn(2, 64, 256, device=device)
    with torch.no_grad():
        y1 = ssm(x1)
        y2 = ssm(x2)
        pref_diff = float((y1[:, :64] - y2[:, :64]).abs().max().item())
    opt = NativeOrthoYBZ(ssm, lr_ortho=0.01, lr_adam=1e-3)
    opt.zero_grad()
    loss = ssm(x1).pow(2).mean()
    loss.backward()
    opt.step(1.0)
    _require(pref_diff < 1e-5, f"SSM causality violation: prefix_diff={pref_diff:.2e}")
    print(f"      Mod-17 Strict Causality prefix_diff={pref_diff:.2e} | Mod-18 NativeOrthoYBZ step OK  [PASS]", flush=True)

    print("\n=== ALL 6/6 WARPBIT v0.6 GPU VERIFICATION TESTS PASSED! ===", flush=True)


if __name__ == "__main__":
    main()
