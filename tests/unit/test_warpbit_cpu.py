"""Pure-CPU unit tests for WarpBit v0.6 (runs in CI with zero GPU required)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from warpbit.v6.f2_fastreg import (
    F2ChirpRotation,
    F2FastRegLinear,
    RandSignH128Rotation,
    VaultKey,
    v7_effective_bits,
)
from warpbit.v6.infinite_ctx import WarpInfBudget
from warpbit.v6.living_sidecar import CA3CA1Hippocampus
from warpbit.v6.watermark import (
    detect_colluders,
    embed_client_watermark,
    extract_group_scales_from_plaintext,
)
from warpbit.vllm_plugin import detect_checkpoint_format


def test_f2_chirp_orthogonality_and_involution():
    rot = F2ChirpRotation(device="cpu")
    eye = torch.eye(128, dtype=torch.float32)
    # R^T R == I (orthogonal)
    assert float((rot.R.t() @ rot.R - eye).abs().max().item()) < 1e-5
    # R^T == R and R^2 == I (symmetric involution)
    assert float((rot.R - rot.R.t()).abs().max().item()) < 1e-6
    assert float((rot.R @ rot.R - eye).abs().max().item()) < 1e-5

    # Inner product invariance: (x R)(w R)^T == x w^T
    torch.manual_seed(0)
    x = torch.randn(4, 256)
    w = torch.randn(8, 256)
    ref = x @ w.t()
    rot_res = rot.forward_x(x) @ rot.rotate_weight(w).t()
    assert float((ref - rot_res).abs().max().item()) < 1e-4

    # Invalid dimension must raise ValueError even under `python -O`
    with pytest.raises(ValueError, match="multiple of 128"):
        rot.forward_x(torch.randn(2, 100))


def test_v7_rand_sign_h128_orthogonality_full_support_and_bitrate():
    rot = RandSignH128Rotation(device="cpu")
    eye = torch.eye(128, dtype=torch.float32)
    # Exact orthogonality: R^T R == I and R R^T == I
    assert float((rot.R.t() @ rot.R - eye).abs().max().item()) < 1e-5
    assert float((rot.R @ rot.R.t() - eye).abs().max().item()) < 1e-5
    # Full 128/128 nonzeros per row (every entry has exact magnitude 1/sqrt(128))
    expected_mag = 128.0 ** -0.5
    assert float((rot.R.abs() - expected_mag).abs().max().item()) < 1e-6

    # Inner product invariance: (x R)(w R)^T == x w^T and exact roundtrip inverse
    torch.manual_seed(1)
    x = torch.randn(4, 256)
    w = torch.randn(8, 256)
    ref = x @ w.t()
    rot_res = rot.forward_x(x) @ rot.rotate_weight(w).t()
    assert float((ref - rot_res).abs().max().item()) < 1e-4
    w_rt = rot.inverse_weight(rot.rotate_weight(w))
    assert float((w - w_rt).abs().max().item()) < 1e-5

    # v0.7 effective bitrate: zero-s0 + per-row FP16 scale (~2.0039 b/w at K=4096)
    assert abs(v7_effective_bits(4, 4096) - 2.00390625) < 1e-9
    assert abs(v7_effective_bits(3, 4096) - 1.50390625) < 1e-9
    assert abs(v7_effective_bits(2, 4096) - 1.00390625) < 1e-9


def test_vault_key_gray_cycle_and_determinism():
    k1 = VaultKey.from_passphrase("warpbit-unit-test-2026")
    k2 = VaultKey.from_passphrase("warpbit-unit-test-2026")
    k3 = VaultKey.from_passphrase("warpbit-unit-test-2027")

    assert torch.equal(k1.p_ord, k2.p_ord)
    assert torch.equal(k1.c_phi, k2.c_phi)
    assert not torch.equal(k1.c_phi, k3.c_phi)

    # Bijection p_pos[p_ord[k]] == k
    p_ord = k1.p_ord.tolist()
    p_pos = k1.p_pos.tolist()
    assert sorted(p_ord) == list(range(64))
    for idx, val in enumerate(p_ord):
        assert p_pos[val] == idx

    # Exact Hamiltonian Gray cycle on Q_6: adjacent vertices differ by exactly 1 bit
    for idx in range(64):
        diff = p_ord[idx] ^ p_ord[(idx + 1) % 64]
        assert diff.bit_count() == 1


def test_f2_fastreg_linear_validation_and_nonpersistent_edge_cache():
    with pytest.raises(ValueError, match="multiple of 128"):
        F2FastRegLinear(in_features=100, out_features=64, rate="1.50b")

    layer = F2FastRegLinear(in_features=256, out_features=64, rate="1.50b")
    sd = layer.state_dict()
    assert "packed_T" in sd and "s0_T" in sd and "sc_T" in sd
    # Expanded codebook must NOT be serialized into state_dict
    assert "edge_u32" not in sd


def test_warpinf_budget_validation_and_sizing():
    with pytest.raises(ValueError, match="head_dim"):
        WarpInfBudget.auto_detect(
            ace_track="1024s", n_attn_layers=10, h_q=16, h_kv=2, head_dim=64, vram_budget_gib=2.0
        )

    with pytest.raises(ValueError, match="bits_mode"):
        WarpInfBudget.auto_detect(
            ace_track="1024s", n_attn_layers=10, h_q=16, h_kv=2, head_dim=128, bits_mode=3, vram_budget_gib=2.0
        )

    b2 = WarpInfBudget.auto_detect(
        ace_track="1024s", n_attn_layers=10, h_q=16, h_kv=2, head_dim=256, bits_mode=2, vram_budget_gib=2.79
    )
    b4 = WarpInfBudget.auto_detect(
        ace_track="1024s", n_attn_layers=10, h_q=16, h_kv=2, head_dim=256, bits_mode=4, vram_budget_gib=2.79
    )
    assert b2.tier1_max_pages_per_layer > b4.tier1_max_pages_per_layer
    assert b2.envelope_alpha == 1.0
    assert b2.tier1_capacity_tokens == b2.tier1_max_pages_per_layer * b2.page_size + b2.tier0_sink + b2.tier0_local
    assert 900_000 < b2.tier1_capacity_tokens < 940_000
    assert b2.bytes_per_compressed_page_per_layer < b4.bytes_per_compressed_page_per_layer


def test_watermark_spread_spectrum_cpu():
    torch.manual_seed(7)
    master = "unit-master-key"
    clients = [f"c_{i:02d}" for i in range(10)]
    base_w = {f"l_{i}": torch.randn(256, 512) for i in range(8)}
    base_sc = extract_group_scales_from_plaintext(base_w, group_size=128)

    colluders = ["c_02", "c_07"]
    colluded_w = {k: torch.zeros_like(v) for k, v in base_w.items()}
    for cid in colluders:
        wm_sc, _ = embed_client_watermark(base_sc, cid, master, epsilon=0.005)
        for k in base_w:
            ratio = (wm_sc[k] / base_sc[k].clamp(min=1e-8)).view(-1, 1)
            colluded_w[k] += (base_w[k].reshape(-1, 128) * ratio).reshape_as(base_w[k]) / len(colluders)

    sus_sc = extract_group_scales_from_plaintext(colluded_w, group_size=128)
    det = detect_colluders(sus_sc, base_sc, clients, master, z_threshold=5.0)
    assert set(det["detected_culprits"]) == set(colluders)


def test_ca3_hippocampus_cpu_roundtrip():
    torch.manual_seed(11)
    hippo = CA3CA1Hippocampus(d_model=128, n_bits=256, device="cpu")
    pairs = [(torch.randn(128), torch.randn(128)) for _ in range(6)]
    for i, (r1, r2) in enumerate(pairs):
        hippo.add_raw_pair(r1, r2, f"fact-{i}")
    hit = hippo.query_raw(pairs[3][0] + 0.1 * torch.randn(128), pairs[3][1] + 0.1 * torch.randn(128))
    assert hit.witnessed and hit.slot_idx == 3 and hit.fact == "fact-3"
    hippo.hot_edit(3, "fact-3-edited")
    upd = hippo.query_raw(pairs[3][0], pairs[3][1])
    assert upd.fact == "fact-3-edited"


def test_detect_checkpoint_format(tmp_path: Path):
    # 1) H4 checkpoint
    d_h4 = tmp_path / "ckpt_h4"
    d_h4.mkdir()
    (d_h4 / "h4_part1.safetensors").write_bytes(b"")
    (d_h4 / "h4_part2.safetensors").write_bytes(b"")
    assert detect_checkpoint_format(str(d_h4)) == "h4"

    # 2) v6_f2 checkpoint
    d_v6 = tmp_path / "ckpt_v6_f2"
    (d_v6 / "layers").mkdir(parents=True)
    (d_v6 / "warpbit_v6_meta.json").write_text(json.dumps({"format": "warpbit_v6_f2"}), encoding="utf-8")
    (d_v6 / "layers" / "layer_00.safetensors").write_bytes(b"")
    assert detect_checkpoint_format(str(d_v6)) == "v6_f2"

    # 3) v6_256s checkpoint
    d_256 = tmp_path / "ckpt_v6_256s"
    (d_256 / "layers").mkdir(parents=True)
    (d_256 / "warpbit_v6_meta.json").write_text(json.dumps({"format": "warpbit_v6_256s_dualpipe"}), encoding="utf-8")
    (d_256 / "layers" / "layer_000.safetensors").write_bytes(b"")
    assert detect_checkpoint_format(str(d_256)) == "v6_256s"

    # 4) Empty / non-WarpBit dir
    empty = tmp_path / "empty"
    empty.mkdir()
    assert detect_checkpoint_format(str(empty)) is None


def test_dit_import_without_triton_works():
    # Importing warpbit.dit must succeed even on platforms without triton (e.g. Windows ComfyUI)
    import warpbit.dit as dit

    assert hasattr(dit, "WarpBitH4DiTLinear")
    assert hasattr(dit, "warpbit_sage_sdpa_context")
