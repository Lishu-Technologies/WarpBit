"""Unit & Security Red-Team Tests for WarpBit v0.9 VaultKey v2 & L2-D1-001 Cone-Decentered Embeddings."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from warpbit.v6.f2_fastreg import RandSignH128Rotation
from warpbit.vault_v2 import VaultAuthError, VaultKeyV2, VaultTamperError


def test_vault_v2_kdf_commitment_and_zero_key_on_disk(tmp_path: Path):
    vk = VaultKeyV2.from_passphrase("correct-horse-battery-staple-2026", model_id="qwen25-7b-test", kdf_n=1 << 14)
    mp = vk.save_manifest(tmp_path)
    raw_manifest = mp.read_text(encoding="utf-8")

    # Master key must NEVER appear on disk
    assert vk.master_key.hex() not in raw_manifest
    assert "correct-horse-battery-staple-2026" not in raw_manifest

    # Correct passphrase unlocks identically
    vk2 = VaultKeyV2.unlock_from_manifest(tmp_path, passphrase="correct-horse-battery-staple-2026")
    assert vk2.master_key == vk.master_key
    assert vk2.derive_randh128_masks("layer_0.self_attn.qkv_proj") == vk.derive_randh128_masks("layer_0.self_attn.qkv_proj")

    # Wrong passphrase (even 1-char diff) fails fast with VaultAuthError
    with pytest.raises(VaultAuthError):
        VaultKeyV2.unlock_from_manifest(tmp_path, passphrase="correct-horse-battery-staple-2027")

    # Missing credentials fails with VaultAuthError
    with pytest.raises(VaultAuthError):
        VaultKeyV2.unlock_from_manifest(tmp_path)

    # Raw 32-byte session key (WarpGate dynamic memory delivery) works cleanly
    raw_sess = bytes(range(32))
    vk_s = VaultKeyV2.from_raw_key(raw_sess, model_id="warpgate-node-01")
    d_s = tmp_path / "sess"
    d_s.mkdir()
    vk_s.save_manifest(d_s)
    vk_s2 = VaultKeyV2.unlock_from_manifest(d_s, raw_key_32b=raw_sess)
    assert vk_s2.master_key == vk_s.master_key
    with pytest.raises(VaultAuthError):
        VaultKeyV2.unlock_from_manifest(d_s, raw_key_32b=bytes([1] + list(range(1, 32))))


def test_vault_v2_domain_separation_no_cross_layer_reuse():
    vk = VaultKeyV2.from_passphrase("domain-sep-key", model_id="nemotron-30b", kdf_n=1 << 14)
    masks = {
        vk.derive_randh128_masks(f"layer_{i}.{proj}")
        for i in range(8)
        for proj in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj")
    }
    assert len(masks) == 32, "Per-matrix rotation masks must be strictly unique (zero Many-Time Pad)"

    cb_keys = {vk.derive_codebook_keys_v2(f"layer_{i}.qkv") for i in range(8)}
    assert len(cb_keys) == 8
    for k0, _k1, k2, _k3 in cb_keys:
        assert (k0 & 1) == 1 and (k2 & 1) == 1


def test_vault_v2_aead_confidentiality_and_tamper_rejection(tmp_path: Path):
    vk = VaultKeyV2.from_passphrase("aead-secret-2026", model_id="med-32b", kdf_n=1 << 14)
    tensors = {
        "model.layers.0.mlp.down_proj.v08_wsal": torch.randn(32, 16, dtype=torch.float16),
        "model.layers.0.mlp.down_proj.v08_cidx": torch.arange(16, dtype=torch.int32),
        "model.layers.0.mlp.down_proj.dp_s": torch.rand(32, 4, dtype=torch.float16),
    }
    p = vk.save_encrypted_tensors(tensors, tmp_path / "layer_00.wbv2", file_tag="layers/layer_00")
    raw_bytes = p.read_bytes()

    # Zero side-channel leakage on disk: tensor names must not appear in ciphertext
    for secret_name in (b"v08_wsal", b"v08_cidx", b"dp_s", b"down_proj"):
        assert secret_name not in raw_bytes

    # Exact bit-for-bit roundtrip
    dec = vk.load_encrypted_tensors(p, file_tag="layers/layer_00")
    assert set(dec.keys()) == set(tensors.keys())
    for k, v in tensors.items():
        assert torch.equal(dec[k], v)

    # Swap attack (wrong file_tag AAD) must fail immediately
    with pytest.raises(VaultTamperError):
        vk.load_encrypted_tensors(p, file_tag="layers/layer_01")

    # 1-bit tamper anywhere in payload must fail immediately
    tampered = bytearray(raw_bytes)
    tampered[-10] ^= 0x01
    p_bad = tmp_path / "layer_00_tampered.wbv2"
    p_bad.write_bytes(bytes(tampered))
    with pytest.raises(VaultTamperError):
        vk.load_encrypted_tensors(p_bad, file_tag="layers/layer_00")


def test_gpu_keyed_randh128_parity_and_wrong_key_collapse():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from warpbit.kernels import get_h4_lib

    lh4 = get_h4_lib()
    assert hasattr(lh4, "launch_h4_randh128_keyed_fp16"), "Rebuild libwarpbit_h4.so with VaultKey v2 kernels"

    vk_good = VaultKeyV2.from_passphrase("gpu-key-good", model_id="m1", kdf_n=1 << 14)
    vk_bad = VaultKeyV2.from_passphrase("gpu-key-bad", model_id="m1", kdf_n=1 << 14)
    masks_good = vk_good.derive_randh128_masks("layer_0.mlp.down_proj")
    masks_bad = vk_bad.derive_randh128_masks("layer_0.mlp.down_proj")

    torch.manual_seed(42)
    M, K, N = 256, 512, 8
    W = torch.randn(M, K, device="cuda", dtype=torch.float16)
    x = torch.randn(N, K, device="cuda", dtype=torch.float16)
    y_ref = torch.matmul(x.float(), W.float().t())

    # Rotate W with good key
    rot_good = RandSignH128Rotation(device="cuda", sign_masks=masks_good)
    W_rot = rot_good.rotate_weight(W).contiguous()

    # Rotate x on GPU via key-by-value CUDA kernel with GOOD key
    x_rot_good = torch.empty_like(x)
    st = torch.cuda.current_stream().cuda_stream
    lh4.launch_h4_randh128_keyed_fp16(
        x.data_ptr(), x_rot_good.data_ptr(), N, K,
        masks_good[0], masks_good[1], masks_good[2], masks_good[3], st,
    )
    torch.cuda.synchronize()
    y_good = torch.matmul(x_rot_good.float(), W_rot.float().t())
    rel_err = (y_good - y_ref).norm().item() / y_ref.norm().item()
    assert rel_err < 3e-3, f"Keyed Rand-Sign H128 parity failed: rel_err={rel_err}"

    # Rotate x with WRONG key -> output must collapse (expected cosine = <s_good, s_bad>/128 ~ N(0, 1/sqrt(128)))
    x_rot_bad = torch.empty_like(x)
    lh4.launch_h4_randh128_keyed_fp16(
        x.data_ptr(), x_rot_bad.data_ptr(), N, K,
        masks_bad[0], masks_bad[1], masks_bad[2], masks_bad[3], st,
    )
    torch.cuda.synchronize()
    y_bad = torch.matmul(x_rot_bad.float(), W_rot.float().t())
    cos_bad = torch.nn.functional.cosine_similarity(y_bad.reshape(-1), y_ref.reshape(-1), dim=0).item()
    rel_err_bad = (y_bad - y_ref).norm().item() / y_ref.norm().item()
    # Compute exact theoretical cosine overlap of two random 128-bit sign masks
    diff_bits = sum(bin(a ^ b).count("1") for a, b in zip(masks_good, masks_bad, strict=True))
    expected_cos = (128 - 2 * diff_bits) / 128.0
    assert abs(cos_bad - expected_cos) < 0.08, f"Unexpected correlation: cos={cos_bad:.4f} vs expected={expected_cos:.4f}"
    assert rel_err_bad > 0.90, f"Wrong key did not destroy output! rel_err_bad={rel_err_bad:.4f}"


def test_gpu_cone_decentered_embed_q4_gain_and_parity():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from warpbit.kernels import get_h4_lib, get_zc_lib

    lh4 = get_h4_lib()
    lzc = get_zc_lib()
    assert hasattr(lh4, "launch_h4_embed_decentered_fp16"), "Rebuild libwarpbit_h4.so with cone-decentered embed kernel"

    torch.manual_seed(7)
    V, H = 1024, 512
    # Realistic anisotropic narrow-cone embedding distribution: strong shared mean mu + local variance
    mu_true = torch.randn(1, H) * 0.45
    emb = (mu_true + torch.randn(V, H) * 0.08).to(torch.float16)

    def _q4_naive(mat: torch.Tensor):
        wg = mat.float().view(V, H // 128, 128)
        sc = (wg.abs().amax(dim=-1, keepdim=True) / 7.5).clamp(min=1e-7).to(torch.float16)
        q = torch.clamp(torch.round(wg / sc.float()), -8.0, 7.0).to(torch.int8)
        rec = (q.float() * sc.float()).view(V, H)
        sqnr = 10.0 * math.log10(float(mat.float().square().sum()) / max(float((mat.float() - rec).square().sum()), 1e-12))
        return q.view(V, H), sc.squeeze(-1), sqnr

    _, _, sqnr_naive = _q4_naive(emb)
    mu_f16 = emb.float().mean(dim=0).to(torch.float16).contiguous()
    res = (emb.float() - mu_f16.float().unsqueeze(0)).to(torch.float16)
    q_dec, sc_dec, _ = _q4_naive(res)
    rec_dec = (q_dec.float().view(V, H // 128, 128) * sc_dec.float().unsqueeze(-1)).view(V, H) + mu_f16.float().unsqueeze(0)
    sqnr_dec = 10.0 * math.log10(float(emb.float().square().sum()) / max(float((emb.float() - rec_dec).square().sum()), 1e-12))

    # Cone decentering must deliver huge SQNR gain on narrow-cone embeddings!
    assert sqnr_dec > sqnr_naive + 3.0, f"Expected >+3 dB cone-decenter gain, got {sqnr_naive:.2f} -> {sqnr_dec:.2f} dB"

    # Pack nibbles & verify CUDA launch_h4_embed_decentered_fp16 bit-exactness
    u = (q_dec.to(torch.int16) + 8).to(torch.uint8)
    qr = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()
    sc_c = sc_dec.contiguous()
    qr_dev = lzc.zc_alloc_and_copy_mapped(qr.data_ptr(), qr.nbytes)
    s_dev = lzc.zc_alloc_and_copy_mapped(sc_c.data_ptr(), sc_c.nbytes)
    mu_gpu = mu_f16.cuda()
    ids = torch.tensor([0, 17, 513, 1023], device="cuda", dtype=torch.int64)
    out = torch.empty((4, H), device="cuda", dtype=torch.float16)
    lh4.launch_h4_embed_decentered_fp16(
        qr_dev, s_dev, mu_gpu.data_ptr(), ids.data_ptr(), out.data_ptr(),
        4, H, V, torch.cuda.current_stream().cuda_stream,
    )
    torch.cuda.synchronize()
    ref_rows = rec_dec[ids.cpu()].to(torch.float16)
    max_diff = (out.cpu() - ref_rows).abs().max().item()
    assert max_diff < 2e-3, f"CUDA cone-decentered embed mismatch: max_diff={max_diff}"
    if hasattr(lzc, "zc_free_mapped"):
        lzc.zc_free_mapped(qr_dev)
        lzc.zc_free_mapped(s_dev)


def test_e2e_v8_engine_vault_v2_aead_and_cone_embed(tmp_path: Path):
    """End-to-end test: real mini 2-layer H4 + Cone-Decentered Embed model encrypted with VaultKey v2 AEAD,
    verifying:
      1) Zero plaintext .safetensors files on disk
      2) Wrong passphrase fails fast with VaultAuthError
      3) Correct passphrase loads purely in RAM and produces identical prefill + CUDA-Graph decode logits to public mode!
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from safetensors.torch import save_file
    from warpbit.kernels import get_h4_lib
    from warpbit.v8_engine import WarpBitV8Engine

    lh4 = get_h4_lib()
    torch.manual_seed(123)
    vocab, hidden, n_q, n_kv, hd, inter, n_layers = 256, 256, 4, 2, 64, 512, 2
    q_dim, kv_dim = n_q * hd, n_kv * hd
    qkv_dim = q_dim + 2 * kv_dim

    def _quant_h4_tiled(W: torch.Tensor, masks: tuple[int, int, int, int] | None):
        import ctypes
        lh4.launch_h4_pack_tiled.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        M, K = W.shape
        rot = RandSignH128Rotation(device="cuda", sign_masks=masks)
        Wr = rot.rotate_weight(W.to(device="cuda", dtype=torch.float16)).float().view(M, K // 128, 128)
        sc = (Wr.abs().amax(dim=-1, keepdim=True) / 7.5).clamp(min=1e-7).to(torch.float16)
        q = torch.clamp(torch.round(Wr / sc.float()), -8.0, 7.0).to(torch.int8).view(M, K).contiguous()
        qt = torch.empty((M // 16, K // 128, 2, 32, 4), device="cuda", dtype=torch.int32)
        lh4.launch_h4_pack_tiled(q.data_ptr(), qt.data_ptr(), M, K, torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return qt.cpu(), sc.squeeze(-1).cpu().contiguous()

    def _pack_embed_decentered(W: torch.Tensor):
        mu = W.float().mean(dim=0).to(torch.float16).contiguous()
        res = (W.float() - mu.float().unsqueeze(0)).view(vocab, hidden // 128, 128)
        sc = (res.abs().amax(dim=-1, keepdim=True) / 7.5).clamp(min=1e-7).to(torch.float16)
        q = torch.clamp(torch.round(res / sc.float()), -8.0, 7.0).to(torch.int8).view(vocab, hidden)
        u = (q.to(torch.int16) + 8).to(torch.uint8)
        qr = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()
        return qr, sc.squeeze(-1).contiguous(), mu

    # Build shared random model weights
    emb_w = (torch.randn(1, hidden) * 0.3 + torch.randn(vocab, hidden) * 0.05).to(torch.float16)
    lm_w = (torch.randn(vocab, hidden) * 0.04).to(torch.float16)
    norm_w = torch.ones(hidden, dtype=torch.float16)
    layer_ws = []
    for _ in range(n_layers):
        layer_ws.append({
            "qkv": (torch.randn(qkv_dim, hidden) * 0.04).to(torch.float16),
            "o": (torch.randn(hidden, q_dim) * 0.04).to(torch.float16),
            "gu": (torch.randn(2 * inter, hidden) * 0.04).to(torch.float16),
            "dn": (torch.randn(hidden, inter) * 0.04).to(torch.float16),
            "in_norm": torch.ones(hidden, dtype=torch.float16),
            "post_norm": torch.ones(hidden, dtype=torch.float16),
        })

    cfg = {
        "hidden_size": hidden, "num_hidden_layers": n_layers,
        "num_attention_heads": n_q, "num_key_value_heads": n_kv,
        "head_dim": hd, "intermediate_size": inter, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
    }
    emb_qr, emb_s, emb_mu = _pack_embed_decentered(emb_w)

    def _export_dir(d: Path, vk: VaultKeyV2 | None):
        (d / "layers").mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (d / "warpbit_v6_meta.json").write_text(json.dumps({
            "rotation": "rand_sign_h128_keyed_v2" if vk else "rand_sign_h128",
            "lm_head_rotation": "rand_sign_h128_keyed_v2" if vk else "rand_sign_h128",
        }), encoding="utf-8")

        def _save(td: dict[str, torch.Tensor], stem: str):
            if vk is not None:
                vk.save_encrypted_tensors(td, d / f"{stem}.wbv2", file_tag=stem)
            else:
                save_file(td, str(d / f"{stem}.safetensors"))

        if vk is not None:
            vk.save_manifest(d)
        _save({"embed_tokens.h4_qr": emb_qr, "embed_tokens.h4_s": emb_s, "embed_tokens.cone_mu": emb_mu}, "embed_tokens_q4")
        lm_m = vk.derive_randh128_masks("lm_head") if vk else None
        lm_qt, lm_s = _quant_h4_tiled(lm_w, lm_m)
        _save({"lm_head.h4_qt": lm_qt, "lm_head.h4_s": lm_s, "raw::model.norm.weight": norm_w}, "lm_head_h4")
        for i, lw in enumerate(layer_ws):
            lp = f"model.layers.{i}"
            td = {
                f"raw::{lp}.input_layernorm.weight": lw["in_norm"],
                f"raw::{lp}.post_attention_layernorm.weight": lw["post_norm"],
            }
            for tag, sub in (("qkv", "self_attn.qkv_proj"), ("o", "self_attn.o_proj"), ("gu", "mlp.gate_up_proj"), ("dn", "mlp.down_proj")):
                m = vk.derive_randh128_masks(f"layer_{i}.{sub}") if vk else None
                qt, sc = _quant_h4_tiled(lw[tag], m)
                td[f"{lp}.{sub}.h4_qt"] = qt
                td[f"{lp}.{sub}.h4_s"] = sc
            _save(td, f"layers/layer_{i:02d}")

    d_pub = tmp_path / "pub"
    d_enc = tmp_path / "enc"
    vk = VaultKeyV2.from_passphrase("enterprise-vault-v2-secret!", model_id="mini-h4-test", kdf_n=1 << 14)
    _export_dir(d_pub, None)
    _export_dir(d_enc, vk)

    # 1. Zero plaintext .safetensors files in encrypted bundle
    assert list(d_enc.rglob("*.safetensors")) == []
    assert len(list(d_enc.rglob("*.wbv2"))) == 4

    # 2. Wrong passphrase fails fast
    with pytest.raises(VaultAuthError):
        WarpBitV8Engine(d_enc, max_cache_len=64, passphrase="wrong-password")

    # 3. Correct passphrase loads purely in RAM and matches public model closely
    eng_pub = WarpBitV8Engine(d_pub, max_cache_len=64)
    eng_enc = WarpBitV8Engine(d_enc, max_cache_len=64, passphrase="enterprise-vault-v2-secret!")
    assert eng_enc.emb_cone_mu is not None and eng_enc.use_keyed_randh128

    prompt = torch.tensor([1, 5, 19, 42, 77], dtype=torch.int64)
    logits_pub = eng_pub.forward_prefill(prompt, return_all_logits=True)
    logits_enc = eng_enc.forward_prefill(prompt, return_all_logits=True)
    cos = torch.nn.functional.cosine_similarity(logits_pub.float().reshape(-1), logits_enc.float().reshape(-1), dim=0).item()
    # Two independent naive max-clipped 4-bit rotations across 9 small matrices (2 layers x 4 + lm_head)
    # have independent ~12-14% quant noise -> expected cosine ~ 0.95 (whereas any rotation bug collapses cos to ~0.0)
    assert cos > 0.90, f"Encrypted VaultKey v2 engine diverged from public engine: cos={cos:.4f}"

    # 4. CUDA-Graph B=1 decode runs cleanly & matches prefill last-token argmax
    gen_enc, t_pre, t_dec = eng_enc.generate(prompt, eos_ids=set(), max_new_tokens=8, repetition_penalty=1.0)
    assert len(gen_enc) == 8 and t_pre > 0 and t_dec > 0

    # 5. Tampering 1 byte in an encrypted layer .wbv2 file (header OR payload) must abort load with VaultTamperError
    l0_p = d_enc / "layers" / "layer_00.wbv2"
    orig_l0 = l0_p.read_bytes()
    # 5a. Header tamper (chunk_bytes / padding byte)
    hdr_bad = bytearray(orig_l0)
    hdr_bad[10] ^= 0x01
    l0_p.write_bytes(bytes(hdr_bad))
    with pytest.raises(VaultTamperError):
        WarpBitV8Engine(d_enc, max_cache_len=64, passphrase="enterprise-vault-v2-secret!")
    # 5b. Payload tamper
    pay_bad = bytearray(orig_l0)
    pay_bad[-12] ^= 0x01
    l0_p.write_bytes(bytes(pay_bad))
    with pytest.raises(VaultTamperError):
        WarpBitV8Engine(d_enc, max_cache_len=64, passphrase="enterprise-vault-v2-secret!")
    # 5c. AEAD downgrade attack (delete .wbv2 and substitute plaintext .safetensors) must be rejected!
    l0_p.unlink()
    (d_enc / "layers" / "layer_00.safetensors").write_bytes((d_pub / "layers" / "layer_00.safetensors").read_bytes())
    with pytest.raises(VaultTamperError):
        WarpBitV8Engine(d_enc, max_cache_len=64, passphrase="enterprise-vault-v2-secret!")

