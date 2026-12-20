"""Exact-shape GPU parity tests for Nemotron-H MoE across ALL 3 tiers: H4 (4.125b), 256S 2.50b, and 256S 2.00b.

100% self-contained (zero private quantizer dependencies) so public CI and external users
can verify CUDA / ROCm-HIP kernel parity across exact Nemotron-Cascade-3-30B-A3B shapes
(up_proj: [1856, 2688], down_proj: [2688, 1856]) with VaultKey v2 per-matrix keyed rotation.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F


def _pack_256s_tier(w: torch.Tensor, rot_R: torch.Tensor, bits: float) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Self-contained exact Viterbi + tiled packer using public `libwarpbit_256s.so` kernels."""
    from warpbit.kernels import get_f2_256s_lib

    ld = get_f2_256s_lib()
    st = torch.cuda.current_stream().cuda_stream
    rows, k = int(w.size(0)), int(w.size(1))
    k_pad = ((k + 255) // 256) * 256
    wp = F.pad(w.cuda().float(), (0, k_pad - k)) if k_pad > k else w.cuda().float()
    wr = torch.matmul(wp.view(rows, k_pad // 128, 128), rot_R)  # [rows, groups, 128]
    groups = k_pad // 128
    # Match exact ih_std scaling (~9.219544 = sqrt(85))
    ih_std = 9.219544457292887
    sc = (wr.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6) / ih_std).to(torch.float16)
    w_sc = (wr / sc.float()).contiguous()

    n_blocks = rows * groups
    w_hat = torch.empty_like(w_sc)
    syms = torch.empty((n_blocks, 64), device="cuda", dtype=torch.uint8)
    q4 = torch.empty((rows // 16, k_pad // 256, 2, 32, 4), device="cuda", dtype=torch.uint32)
    if bits == 2.5:
        ld.launch_viterbi_256s_2p5(w_sc.data_ptr(), w_hat.data_ptr(), syms.data_ptr(), n_blocks, st)
        q1 = torch.empty((rows // 16, k_pad // 256, 2, 32), device="cuda", dtype=torch.uint32)
        ld.launch_pack_256s_2p5(syms.data_ptr(), q4.data_ptr(), q1.data_ptr(), rows, k_pad, st)
        return q4.cpu(), q1.cpu(), sc.squeeze(-1).cpu()
    ld.launch_viterbi_256s_2b(w_sc.data_ptr(), w_hat.data_ptr(), syms.data_ptr(), n_blocks, st)
    ld.launch_pack_256s_2b(syms.data_ptr(), q4.data_ptr(), rows, k_pad, st)
    return q4.cpu(), None, sc.squeeze(-1).cpu()


def _pack_h4_tiled(w: torch.Tensor, rot_R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Self-contained H4 (4.125 b/w) tiled packer matching `launch_h4_project_fp16` layout."""
    rows, k = int(w.size(0)), int(w.size(1))
    k_pad = ((k + 127) // 128) * 128
    wp = F.pad(w.cuda().float(), (0, k_pad - k)) if k_pad > k else w.cuda().float()
    wr = torch.matmul(wp.view(rows, k_pad // 128, 128), rot_R)  # [rows, groups, 128]
    groups = k_pad // 128
    s = (wr.abs().amax(dim=-1, keepdim=True) * 0.85 / 7.0).clamp(min=1e-6).to(torch.float16)
    q = (torch.round(wr / s.float()).clamp(-8, 7) + 8).to(torch.int64)
    # Tiled Marlin nibble-interleaved layout matching `h4_kernels.cu` & `nemotron_fast_kernels.cu`:
    # [0, 1, 2, 3, 4, 5, 6, 7] -> bit shifts [0, 16, 4, 20, 8, 24, 12, 28]
    q = q.view(rows // 16, 2, 8, groups, 4, 4, 8)  # [rt, half, g, grp, t, chunk4, nib8]
    q = q.permute(0, 3, 1, 2, 4, 5, 6).contiguous()  # [rt, grp, half, g, t, 4, 8]
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], device="cuda", dtype=torch.int64)
    packed = ((q << shifts).sum(dim=-1)).to(torch.uint32)  # [rt, grp, half, 8, 4, 4]
    packed = packed.view(rows // 16, groups, 2, 32, 4)
    return packed.cpu(), s.squeeze(-1).cpu()


def test_nemotron_exact_shape_all_three_moe_tiers():
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    from warpbit.kernels import get_f2_256s_lib
    from warpbit.nemotron_h_engine import WarpBit256SMoE, WarpBitH4MoE
    from warpbit.v6.f2_fastreg import RandSignH128Rotation
    from warpbit.vault_v2 import VaultKeyV2

    vk = VaultKeyV2.from_raw_key(bytes(range(32)), model_id="nemotron-test")
    k0, k1, k2, k3 = vk.derive_codebook_keys_v2("global_256s_v1compat")
    get_f2_256s_lib().f2_256s_set_vault_keys(k0, k1, k2, k3)

    scratch = {
        "tmp_f32": torch.empty((8 * 4096,), device="cuda", dtype=torch.float32),
        "prefill_buf": torch.empty((4096 * 4096,), device="cuda", dtype=torch.float16),
    }

    # Exact Nemotron-Cascade-3-30B-A3B routed expert dimensions:
    # up_proj: [1856, 2688] (non-256-multiple), down_proj: [2688, 1856] (non-128 & non-256 multiple)
    torch.manual_seed(0)
    ups = [torch.randn(1856, 2688, dtype=torch.bfloat16) * 0.02 for _ in range(4)]
    dns = [torch.randn(2688, 1856, dtype=torch.bfloat16) * 0.02 for _ in range(4)]

    x1 = torch.randn(1, 2688, device="cuda", dtype=torch.bfloat16)
    x4 = torch.randn(4, 2688, device="cuda", dtype=torch.bfloat16)
    idx1 = torch.tensor([[0, 2]], device="cuda", dtype=torch.int64)
    w1 = torch.tensor([[1.5, 1.0]], device="cuda", dtype=torch.float32)
    idx4 = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3]], device="cuda", dtype=torch.int64)
    w4 = torch.ones((4, 2), device="cuda", dtype=torch.float32) * 1.25

    def _ref(x, idx, w):
        out = torch.zeros_like(x, dtype=torch.float32)
        for t in range(x.size(0)):
            for s in range(idx.size(1)):
                e = int(idx[t, s])
                u = F.linear(x[t : t + 1].float(), ups[e].cuda().float())
                a = F.relu(u).square()
                d = F.linear(a, dns[e].cuda().float())
                out[t : t + 1] += d * w[t, s]
        return out

    r1 = _ref(x1, idx1, w1)
    r4 = _ref(x4, idx4, w4)

    m_up = vk.derive_randh128_masks("layer_1.mixer.experts.up_proj")
    m_dn = vk.derive_randh128_masks("layer_1.mixer.experts.down_proj")
    rot_up = RandSignH128Rotation(device=torch.device("cuda"), sign_masks=m_up)
    rot_dn = RandSignH128Rotation(device=torch.device("cuda"), sign_masks=m_dn)

    # 1. Tier H4 (4.125 b/w)
    uqt, usc, dqt, dsc = [], [], [], []
    for u, d in zip(ups, dns, strict=True):
        q, s = _pack_h4_tiled(u, rot_up.R)
        uqt.append(q)
        usc.append(s)
        q, s = _pack_h4_tiled(d, rot_dn.R)
        dqt.append(q)
        dsc.append(s)
    m_h4 = WarpBitH4MoE(
        torch.stack(uqt), torch.stack(usc), torch.stack(dqt), torch.stack(dsc),
        2688, 1856, scratch, up_rot_masks=m_up, dn_rot_masks=m_dn,
    )
    y_h4_b1 = m_h4.forward_moe(x1, idx1, w1).float()
    y_h4_pf = m_h4.forward_moe(x4, idx4, w4).float()
    y_h4_pf1 = m_h4.forward_moe(torch.cat([x1, x1]), torch.cat([idx1, idx1]), torch.cat([w1, w1]))[0:1].float()
    assert F.cosine_similarity(y_h4_b1.reshape(-1), r1.reshape(-1), dim=0).item() > 0.985
    assert F.cosine_similarity(y_h4_pf.reshape(-1), r4.reshape(-1), dim=0).item() > 0.985
    assert F.cosine_similarity(y_h4_b1.reshape(-1), y_h4_pf1.reshape(-1), dim=0).item() > 0.9999

    # 2. Tier 256S 2.50b
    uq4, uq1, us, dq4, dq1, ds = [], [], [], [], [], []
    for u, d in zip(ups, dns, strict=True):
        a, b, c = _pack_256s_tier(u, rot_up.R, bits=2.5)
        uq4.append(a)
        uq1.append(b)
        us.append(c)
        a, b, c = _pack_256s_tier(d, rot_dn.R, bits=2.5)
        dq4.append(a)
        dq1.append(b)
        ds.append(c)
    m_25 = WarpBit256SMoE(
        torch.stack(uq4), torch.stack(uq1), torch.stack(us),
        torch.stack(dq4), torch.stack(dq1), torch.stack(ds),
        2688, 1856, scratch, up_rot_masks=m_up, dn_rot_masks=m_dn,
    )
    y_25_b1 = m_25.forward_moe(x1, idx1, w1).float()
    y_25_pf = m_25.forward_moe(x4, idx4, w4).float()
    y_25_pf1 = m_25.forward_moe(torch.cat([x1, x1]), torch.cat([idx1, idx1]), torch.cat([w1, w1]))[0:1].float()
    assert F.cosine_similarity(y_25_b1.reshape(-1), r1.reshape(-1), dim=0).item() > 0.90
    assert F.cosine_similarity(y_25_pf.reshape(-1), r4.reshape(-1), dim=0).item() > 0.90
    assert F.cosine_similarity(y_25_b1.reshape(-1), y_25_pf1.reshape(-1), dim=0).item() > 0.9995

    # 3. Tier 256S 2.00b (NEW multi-tier MoE kernel: launch_f2_256s_2b_moe_b1)
    uq4_2, us_2, dq4_2, ds_2 = [], [], [], []
    for u, d in zip(ups, dns, strict=True):
        a, _, c = _pack_256s_tier(u, rot_up.R, bits=2.0)
        uq4_2.append(a)
        us_2.append(c)
        a, _, c = _pack_256s_tier(d, rot_dn.R, bits=2.0)
        dq4_2.append(a)
        ds_2.append(c)
    m_20 = WarpBit256SMoE(
        torch.stack(uq4_2), None, torch.stack(us_2),
        torch.stack(dq4_2), None, torch.stack(ds_2),
        2688, 1856, scratch, up_rot_masks=m_up, dn_rot_masks=m_dn,
    )
    y_20_b1 = m_20.forward_moe(x1, idx1, w1).float()
    y_20_pf = m_20.forward_moe(x4, idx4, w4).float()
    y_20_pf1 = m_20.forward_moe(torch.cat([x1, x1]), torch.cat([idx1, idx1]), torch.cat([w1, w1]))[0:1].float()
    cos_20_b1 = F.cosine_similarity(y_20_b1.reshape(-1), r1.reshape(-1), dim=0).item()
    cos_20_pf = F.cosine_similarity(y_20_pf.reshape(-1), r4.reshape(-1), dim=0).item()
    cos_20_eq = F.cosine_similarity(y_20_b1.reshape(-1), y_20_pf1.reshape(-1), dim=0).item()
    assert cos_20_b1 > 0.85 and cos_20_pf > 0.85, f"2.00b MoE parity low: B1={cos_20_b1:.4f} PF={cos_20_pf:.4f}"
    assert cos_20_eq > 0.9995, f"2.00b MoE B1 vs Prefill mismatch: {cos_20_eq:.6f}"
