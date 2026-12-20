"""Official-Method Quality, Latency, VRAM & Kernel Verification for WarpBit v0.6 DiT (4 Flagship Models) + MoE (2 Flagship Models).

Runs on RTX 3060 12 GB with 100% real WarpBit v0.6 checkpoints from $WARPBIT_V6_ROOT:
  Part 1 (MoE): Qwen4-35B-A3B-WarpBit-1Bit (1.00b, 256E) & Qwen3-Omni-30B-A3B-WarpBit-T1.5 (1.50b, 128E)
    - Live 1-launch fused 3D MoE Top-8 FP16 GEMV (`f2_moe_gemv_v4_fp16`) on REAL checkpoint weights
    - Exact numerical parity vs reference dequant (rel_err) + wrong-key cryptographic lock check (cos)
  Part 2 (DiT Image End-to-End): Qwen-Image-2512 (20B MMDiT)
    - Official `QwenImagePipeline` 1024x1024 x 30 steps (seed=42, real Qwen2.5-VL-7B prompt embeddings)
    - Generates REAL PNGs for BOTH `v0.6 H4-Chirp` and `v0.6 v6_f2_x10`
    - Computes exact PSNR/MAE vs v0.2 H4 reference & H4-Chirp vs v6_f2_x10, plus 16px FFT grid score!
  Part 3 (DiT Video Official Transformer Steps): Wan2.2-T2V-A14B (27B), HunyuanVideo-13B, LTX-2-19B
    - Real official Diffusers Transformer forward passes (both `v0.6 H4-Chirp` and `v0.6 v6_f2_x10`)
    - Exact resident/peak VRAM, step latency (s/step), and H4-Chirp vs v6_f2_x10 velocity cosine similarity!
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

from warpbit.dit import clear_dit_scratch, load_warpbit_dit_into_module
from warpbit.v6 import F2ChirpRotation, VaultKey
from warpbit.v6._ext import get_f2v3_ext


def _load_edge_u32(vault_path: Path, bits: int, device: torch.device) -> torch.Tensor:
    ext = get_f2v3_ext()
    vk_raw = json.loads(vault_path.read_text(encoding="utf-8"))
    vault = VaultKey(
        name=vk_raw["name"],
        p_ord=torch.tensor(vk_raw["p_ord"], dtype=torch.uint8),
        p_pos=torch.tensor(vk_raw["p_pos"], dtype=torch.uint8),
        c_phi=torch.tensor(vk_raw["c_phi"], dtype=torch.int64),
        digest=torch.tensor(vk_raw["digest"], dtype=torch.uint8),
    )
    vault.upload_to_gpu(device)
    return ext.build_f2_edge_cache(bits).to(device)


def _wrong_edge_u32(bits: int, device: torch.device) -> torch.Tensor:
    ext = get_f2v3_ext()
    wv = VaultKey.from_passphrase("unauthorized-wrong-key-2026", name="wrong")
    wv.upload_to_gpu(device)
    return ext.build_f2_edge_cache(bits).to(device)

REPO_ROOT = Path(__file__).resolve().parent.parent
V6_ROOT = Path(os.environ.get("WARPBIT_V6_ROOT", "./models/v6_verify"))
BF16_ROOT = Path(os.environ.get("WARPBIT_BF16_ROOT", "./models/bf16"))
DIT_CACHE_ROOT = Path(os.environ.get("WARPBIT_DIT_CACHE", "./models/dit_cache"))
OUT_DIR = REPO_ROOT / "output" / "v6_verify_media"
OUT_JSON = REPO_ROOT / "output" / "eval_v6_dit_and_moe.json"


def _cleanup():
    clear_dit_scratch()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def _grid16_fft_score(img_u8: np.ndarray) -> float:
    """Measure 16px periodic grid energy ratio in 2D FFT (lower = cleaner, no block artifacts)."""
    gray = img_u8.astype(np.float32).mean(axis=2)
    gray -= gray.mean()
    spec = np.abs(np.fft.fft2(gray))
    H, W = spec.shape
    ky, kx = H // 16, W // 16
    peak = (spec[ky, 0] + spec[0, kx] + spec[ky, kx]) / 3.0
    bg = float(np.median(spec[ky - 4 : ky + 5, kx - 4 : kx + 5]) + 1e-6)
    return float(peak / bg)


def _psnr_mae(a_u8: np.ndarray, b_u8: np.ndarray) -> tuple[float, float]:
    a = a_u8.astype(np.float32)
    b = b_u8.astype(np.float32)
    mse = float(np.mean((a - b) ** 2))
    psnr = 99.0 if mse < 1e-10 else float(10.0 * math.log10((255.0 ** 2) / mse))
    mae = float(np.mean(np.abs(a - b)))
    return psnr, mae


@torch.inference_mode()
def bench_moe_real(device: torch.device) -> dict:
    print("\n================ [PART 1] REAL MoE v0.6 1-LAUNCH 3D KERNEL BENCHMARK ================", flush=True)
    ext = get_f2v3_ext()
    chirp = F2ChirpRotation(device=device)
    out = {}

    # 1A. Qwen4-35B-A3B-WarpBit-1Bit (1.00b, bits=2, 256 experts, 3D packed)
    q4_dir = V6_ROOT / "Qwen4-35B-A3B-WarpBit-1Bit"
    q4_meta = json.loads((q4_dir / "warpbit_v6_moe_meta.json").read_text())
    q4_edge = _load_edge_u32(q4_dir / "vault_key_384b.json", bits=2, device=device)
    wrong_edge = _wrong_edge_u32(bits=2, device=device)

    q4_res = {
        "expert_bits": q4_meta["expert_f2_payload_bits"],
        "expert_sqnr_db": q4_meta["expert_sqnr_db"],
        "dense_h4_sqnr_db": q4_meta["dense_h4_chirp_sqnr_db"],
        "gpu_weights_gib": q4_meta["gpu_weights_gib"],
        "ple_cpu_gib": q4_meta["ple_cpu_gib"],
        "layers": {},
    }
    for proj in ("gate_up_proj", "down_proj"):
        base = f"model.language_model.layers.0.mlp.experts.{proj}"
        sh = q4_dir / q4_meta["gpu_weight_map"][base + ".f2_p"]
        with safe_open(str(sh), framework="pt", device="cpu") as f:
            p = f.get_tensor(base + ".f2_p").to(device)      # [E, rows, G, 4]
            s0 = f.get_tensor(base + ".f2_s0").to(device)    # [E, rows, G]
            sc = f.get_tensor(base + ".f2_sc").to(device)    # [E, rows, G]
        E, rows, G, wpg = p.shape
        K = G * 128
        top_k = 8
        eids = torch.tensor([3, 17, 42, 88, 129, 177, 205, 241], device=device, dtype=torch.int64)
        x = torch.randn(top_k, K, device=device, dtype=torch.float16)
        x_rot = chirp.forward_x(x).contiguous()

        # Reference dequant check on expert 0 of top_k
        e0 = int(eids[0].item())
        w0 = torch.empty((rows, K), device=device, dtype=torch.float16)
        ext.f2_decode_fast_into(p[e0].contiguous(), s0[e0].contiguous(), sc[e0].contiguous(), q4_edge, w0, 2)
        ref0 = (x_rot[0:1].float() @ w0.float().T).squeeze(0)

        w0_bad = torch.empty((rows, K), device=device, dtype=torch.float16)
        ext.f2_decode_fast_into(p[e0].contiguous(), s0[e0].contiguous(), sc[e0].contiguous(), wrong_edge, w0_bad, 2)
        bad_cos = float(F.cosine_similarity(w0.float().flatten(), w0_bad.float().flatten(), dim=0).item())

        y_fast = ext.f2_moe_gemv_v4_fp16(p, s0, sc, x_rot, eids, q4_edge, 2)
        rel_err = float((y_fast[0].float() - ref0).norm() / (ref0.norm() + 1e-8))

        # Benchmark 100 iters
        for _ in range(15):
            _ = ext.f2_moe_gemv_v4_fp16(p, s0, sc, x_rot, eids, q4_edge, 2)
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        for _ in range(100):
            _ = ext.f2_moe_gemv_v4_fp16(p, s0, sc, x_rot, eids, q4_edge, 2)
        ev1.record()
        torch.cuda.synchronize()
        ms = ev0.elapsed_time(ev1) / 100.0
        q4_res["layers"][proj] = {
            "shape": f"E={E}, TopK={top_k}, {rows}x{K}",
            "latency_ms": round(ms, 4),
            "rel_err": round(rel_err, 6),
            "wrong_key_cos": round(bad_cos, 6),
        }
        print(f"  [Qwen4-35B-1Bit] {proj:12s} ({E}E, Top-{top_k}, {rows}x{K}): {ms:.4f} ms | rel_err={rel_err:.2e} | wrong_key_cos={bad_cos:+.5f}", flush=True)
        del p, s0, sc, w0, w0_bad
    out["Qwen4-35B-A3B-WarpBit-1Bit"] = q4_res
    _cleanup()

    # 1B. Qwen3-Omni-30B-A3B-WarpBit-T1.5 (1.50b, bits=3, 128 experts stacked into 3D)
    om_dir = V6_ROOT / "Qwen3-Omni-30B-A3B-WarpBit-T1.5"
    om_meta = json.loads((om_dir / "warpbit_v6_moe_meta.json").read_text())
    om_edge = _load_edge_u32(om_dir / "vault_key_384b.json", bits=3, device=device)
    om_wrong = _wrong_edge_u32(bits=3, device=device)
    om_res = {
        "expert_bits": om_meta["expert_f2_payload_bits"],
        "expert_sqnr_db": om_meta["expert_sqnr_db"],
        "dense_h4_sqnr_db": om_meta["dense_h4_chirp_sqnr_db"],
        "gpu_weights_gib": om_meta["gpu_weights_gib"],
        "layers": {},
    }
    # Load 128 experts of layer 0 gate_proj and down_proj
    open_sh = {}
    for proj in ("gate_proj", "down_proj"):
        ps, s0s, scs = [], [], []
        for ei in range(128):
            base = f"thinker.model.layers.0.mlp.experts.{ei}.{proj}"
            sh_name = om_meta["gpu_weight_map"][base + ".f2_p"]
            if sh_name not in open_sh:
                open_sh[sh_name] = safe_open(str(om_dir / sh_name), framework="pt", device="cpu")
            f = open_sh[sh_name]
            ps.append(f.get_tensor(base + ".f2_p"))
            s0s.append(f.get_tensor(base + ".f2_s0"))
            scs.append(f.get_tensor(base + ".f2_sc"))
        p = torch.stack(ps, dim=0).to(device)
        s0 = torch.stack(s0s, dim=0).to(device)
        sc = torch.stack(scs, dim=0).to(device)
        E, rows, G, wpg = p.shape
        K = G * 128
        top_k = 8
        eids = torch.tensor([1, 9, 23, 44, 67, 89, 102, 121], device=device, dtype=torch.int64)
        x = torch.randn(top_k, K, device=device, dtype=torch.float16)
        x_rot = chirp.forward_x(x).contiguous()

        e0 = int(eids[0].item())
        w0 = torch.empty((rows, K), device=device, dtype=torch.float16)
        ext.f2_decode_fast_into(p[e0].contiguous(), s0[e0].contiguous(), sc[e0].contiguous(), om_edge, w0, 3)
        ref0 = (x_rot[0:1].float() @ w0.float().T).squeeze(0)

        w0_bad = torch.empty((rows, K), device=device, dtype=torch.float16)
        ext.f2_decode_fast_into(p[e0].contiguous(), s0[e0].contiguous(), sc[e0].contiguous(), om_wrong, w0_bad, 3)
        bad_cos = float(F.cosine_similarity(w0.float().flatten(), w0_bad.float().flatten(), dim=0).item())

        y_fast = ext.f2_moe_gemv_v4_fp16(p, s0, sc, x_rot, eids, om_edge, 3)
        rel_err = float((y_fast[0].float() - ref0).norm() / (ref0.norm() + 1e-8))

        for _ in range(15):
            _ = ext.f2_moe_gemv_v4_fp16(p, s0, sc, x_rot, eids, om_edge, 3)
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        for _ in range(100):
            _ = ext.f2_moe_gemv_v4_fp16(p, s0, sc, x_rot, eids, om_edge, 3)
        ev1.record()
        torch.cuda.synchronize()
        ms = ev0.elapsed_time(ev1) / 100.0
        om_res["layers"][proj] = {
            "shape": f"E={E}, TopK={top_k}, {rows}x{K}",
            "latency_ms": round(ms, 4),
            "rel_err": round(rel_err, 6),
            "wrong_key_cos": round(bad_cos, 6),
        }
        print(f"  [Qwen3-Omni-1.5B] {proj:12s} ({E}E, Top-{top_k}, {rows}x{K}): {ms:.4f} ms | rel_err={rel_err:.2e} | wrong_key_cos={bad_cos:+.5f}", flush=True)
        del p, s0, sc, w0, w0_bad
    open_sh.clear()
    out["Qwen3-Omni-30B-A3B-WarpBit-T1.5"] = om_res
    _cleanup()
    return out


@torch.inference_mode()
def bench_qwen_image_end2end(device: torch.device) -> dict:
    print("\n================ [PART 2] OFFICIAL QWEN-IMAGE-2512 1024x1024 END-TO-END ================", flush=True)
    from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, QwenImagePipeline, QwenImageTransformer2DModel
    from transformers import Qwen2Tokenizer

    base = BF16_ROOT / "Qwen-Image-2512"
    emb = torch.load(DIT_CACHE_ROOT / "qwen_image_verify" / "qwen_image_prompt_embeds_seed42.pt", map_location="cpu", weights_only=False)
    p_emb, p_mask = emb["p_emb"], emb["p_mask"]
    n_emb, n_mask = emb["n_emb"], emb["n_mask"]
    tokenizer = Qwen2Tokenizer.from_pretrained(str(base / "tokenizer"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = {}
    imgs = {}
    steps = 30
    H, W = 1024, 1024

    for tag, folder in [
        ("v6_H4_Chirp", V6_ROOT / "Qwen-Image-2512-WarpBit-H4" / "transformer"),
        ("v6_F2_X10", V6_ROOT / "Qwen-Image-2512-WarpBit-T2.5" / "transformer"),
    ]:
        _cleanup()
        t_ld = time.perf_counter()
        transformer, info = load_warpbit_dit_into_module(
            QwenImageTransformer2DModel, folder, device=device, raw_dtype=torch.bfloat16
        )
        res_gb = torch.cuda.memory_allocated(device) / 1024**3
        ld_s = time.perf_counter() - t_ld
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(base / "scheduler"))
        vae = AutoencoderKLQwenImage.from_pretrained(str(base / "vae"), torch_dtype=torch.bfloat16)
        pipe = QwenImagePipeline(scheduler=scheduler, vae=vae, text_encoder=None, tokenizer=tokenizer, transformer=transformer)

        torch.cuda.reset_peak_memory_stats(device)
        t_gen = time.perf_counter()
        latents = pipe(
            prompt_embeds=p_emb.to(device=device, dtype=torch.bfloat16),
            prompt_embeds_mask=p_mask.to(device=device),
            negative_prompt_embeds=n_emb.to(device=device, dtype=torch.bfloat16),
            negative_prompt_embeds_mask=n_mask.to(device=device),
            true_cfg_scale=4.0,
            height=H,
            width=W,
            num_inference_steps=steps,
            generator=torch.Generator(device=device).manual_seed(42),
            output_type="latent",
        ).images
        torch.cuda.synchronize()
        denoise_s = time.perf_counter() - t_gen
        peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3

        del transformer, pipe
        _cleanup()

        vae = vae.to(device)
        lat = QwenImagePipeline._unpack_latents(latents, H, W, vae_scale_factor=8).to(vae.dtype)
        lat_mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(lat.device, lat.dtype)
        lat_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(lat.device, lat.dtype)
        lat = lat / lat_std + lat_mean
        img_t = vae.decode(lat, return_dict=False)[0][:, :, 0]
        img_u8 = ((img_t / 2.0 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy() * 255.0).round().astype(np.uint8)
        del vae, lat, img_t
        _cleanup()

        out_png = OUT_DIR / f"qwen_image_2512_{tag}_seed42.png"
        Image.fromarray(img_u8).save(str(out_png))
        grid_score = _grid16_fft_score(img_u8)
        imgs[tag] = img_u8
        res[tag] = {
            "mode": info["mode"],
            "load_s": round(ld_s, 2),
            "resident_gib": round(res_gb, 3),
            "peak_gib": round(peak_gb, 3),
            "denoise_s": round(denoise_s, 2),
            "sec_per_step": round(denoise_s / steps, 2),
            "grid16_fft_ratio": round(grid_score, 3),
            "png": str(out_png),
        }
        print(
            f"  [Qwen-Image-2512 {tag}] mode={info['mode']} | Res={res_gb:.2f} GiB | Peak={peak_gb:.2f} GiB | "
            f"{denoise_s:.1f}s ({denoise_s/steps:.2f} s/step) | 16px-FFT={grid_score:.2f} -> {out_png}",
            flush=True,
        )

    psnr_v6, mae_v6 = _psnr_mae(imgs["v6_H4_Chirp"], imgs["v6_F2_X10"])
    res["psnr_v6_F2_vs_H4_db"] = round(psnr_v6, 2)
    res["mae_v6_F2_vs_H4"] = round(mae_v6, 2)
    ref_v02_p = DIT_CACHE_ROOT / "qwen_image_verify" / "qwen_image_2512_H4_seed42.png"
    if ref_v02_p.exists():
        ref_v02 = np.array(Image.open(str(ref_v02_p)))
        p_h4, m_h4 = _psnr_mae(imgs["v6_H4_Chirp"], ref_v02)
        p_f2, m_f2 = _psnr_mae(imgs["v6_F2_X10"], ref_v02)
        res["psnr_v6H4_vs_v02H4_db"] = round(p_h4, 2)
        res["mae_v6H4_vs_v02H4"] = round(m_h4, 2)
        res["psnr_v6F2_vs_v02H4_db"] = round(p_f2, 2)
        res["mae_v6F2_vs_v02H4"] = round(m_f2, 2)
        print(f"  [PSNR Compare] v6_H4 vs v0.2_H4 = {p_h4:.2f} dB (MAE={m_h4:.2f}) | v6_F2 vs v6_H4 = {psnr_v6:.2f} dB (MAE={mae_v6:.2f})", flush=True)
    return res


@torch.inference_mode()
def bench_video_dits_steps(device: torch.device) -> dict:
    print("\n================ [PART 3] OFFICIAL VIDEO DiT TRANSFORMER VERIFICATION (3 MODELS x 2 TIERS) ================", flush=True)
    from diffusers import HunyuanVideoTransformer3DModel, LTX2VideoTransformer3DModel, WanTransformer3DModel

    out = {}

    # 3A. Wan2.2-T2V-A14B (832x480x33f -> latent [1, 16, 9, 60, 104], text [1, 512, 4096])
    print("  -- Wan2.2-T2V-A14B (14B expert, 832x480x33f) --", flush=True)
    gen = torch.Generator(device="cpu").manual_seed(42)
    wan_lat = torch.randn((1, 16, 9, 60, 104), generator=gen, dtype=torch.bfloat16)
    wan_txt = torch.randn((1, 512, 4096), generator=gen, dtype=torch.bfloat16)
    wan_t = torch.tensor([500], dtype=torch.long)
    wan_outs = {}
    wan_res = {}
    for tag, ckpt in [
        ("v6_H4_Chirp", V6_ROOT / "Wan2.2-T2V-A14B-WarpBit-H4" / "transformer"),
        ("v6_F2_X10", V6_ROOT / "Wan2.2-T2V-A14B-WarpBit-T2.5" / "transformer"),
    ]:
        _cleanup()
        model, info = load_warpbit_dit_into_module(WanTransformer3DModel, ckpt, device=device, raw_dtype=torch.bfloat16)
        res_gb = torch.cuda.memory_allocated(device) / 1024**3
        torch.cuda.reset_peak_memory_stats(device)
        # Warmup + timed step
        _ = model(wan_lat.to(device), wan_t.to(device), wan_txt.to(device), return_dict=False)[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        y = model(wan_lat.to(device), wan_t.to(device), wan_txt.to(device), return_dict=False)[0]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3
        wan_outs[tag] = y.float().cpu()
        wan_res[tag] = {
            "mode": info["mode"],
            "resident_gib": round(res_gb, 3),
            "peak_gib": round(peak_gb, 3),
            "single_pass_s": round(dt, 2),
            "cfg_step_est_s": round(dt * 2.0, 2),
            "finite": bool(torch.isfinite(y).all().item()),
        }
        print(f"    [{tag}] Res={res_gb:.2f} GiB | Peak={peak_gb:.2f} GiB | 1-pass={dt:.2f}s (CFG~{dt*2:.2f}s/step)", flush=True)
        del model, y
        _cleanup()
    wan_cos = float(F.cosine_similarity(wan_outs["v6_H4_Chirp"].flatten(), wan_outs["v6_F2_X10"].flatten(), dim=0).item())
    wan_res["velocity_cos_F2_vs_H4"] = round(wan_cos, 5)
    print(f"    [Wan2.2 Velocity Cosine (v6_F2 vs v6_H4)] = {wan_cos:.5f}", flush=True)
    out["Wan2.2-T2V-A14B"] = wan_res

    # 3B. HunyuanVideo-13B (768x448x33f -> latent [1, 16, 9, 56, 96], real cached Llama3+CLIP embeds)
    print("  -- HunyuanVideo-13B (13B MMDiT, 768x448x33f, real cached embeds) --", flush=True)
    hy_emb = torch.load(DIT_CACHE_ROOT / "cache_hy13b_embeds.pt", map_location="cpu", weights_only=False)
    gen = torch.Generator(device="cpu").manual_seed(42)
    hy_lat = torch.randn((1, 16, 9, 56, 96), generator=gen, dtype=torch.bfloat16)
    hy_t = torch.tensor([500.0], dtype=torch.bfloat16)
    hy_g = torch.tensor([6000.0], dtype=torch.bfloat16)
    hy_outs = {}
    hy_res = {}
    for tag, ckpt in [
        ("v6_H4_Chirp", V6_ROOT / "HunyuanVideo-13B-WarpBit-H4" / "transformer"),
        ("v6_F2_X10", V6_ROOT / "HunyuanVideo-13B-WarpBit-T2.5" / "transformer"),
    ]:
        _cleanup()
        model, info = load_warpbit_dit_into_module(HunyuanVideoTransformer3DModel, ckpt, device=device, raw_dtype=torch.bfloat16)
        res_gb = torch.cuda.memory_allocated(device) / 1024**3
        torch.cuda.reset_peak_memory_stats(device)
        kwargs = dict(
            hidden_states=hy_lat.to(device),
            timestep=hy_t.to(device),
            encoder_hidden_states=hy_emb["prompt_embeds"].to(device=device, dtype=torch.bfloat16),
            encoder_attention_mask=hy_emb["prompt_attention_mask"].to(device=device),
            pooled_projections=hy_emb["pooled_prompt_embeds"].to(device=device, dtype=torch.bfloat16),
            guidance=hy_g.to(device),
            return_dict=False,
        )
        _ = model(**kwargs)[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        y = model(**kwargs)[0]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3
        hy_outs[tag] = y.float().cpu()
        hy_res[tag] = {
            "mode": info["mode"],
            "resident_gib": round(res_gb, 3),
            "peak_gib": round(peak_gb, 3),
            "step_s": round(dt, 2),
            "finite": bool(torch.isfinite(y).all().item()),
        }
        print(f"    [{tag}] Res={res_gb:.2f} GiB | Peak={peak_gb:.2f} GiB | step={dt:.2f}s (v0.2 H4 was 49.94s!)", flush=True)
        del model, y
        _cleanup()
    hy_cos = float(F.cosine_similarity(hy_outs["v6_H4_Chirp"].flatten(), hy_outs["v6_F2_X10"].flatten(), dim=0).item())
    hy_res["velocity_cos_F2_vs_H4"] = round(hy_cos, 5)
    print(f"    [HunyuanVideo-13B Velocity Cosine (v6_F2 vs v6_H4)] = {hy_cos:.5f}", flush=True)
    out["HunyuanVideo-13B"] = hy_res

    # 3C. LTX-2-19B (19B Audio+Video Joint DiT, 768x512x49f, real cached Gemma3+Connector embeds)
    print("  -- LTX-2-19B (19B Audio+Video DiT, 768x512x49f, real cached embeds) --", flush=True)
    ltx_emb = torch.load(DIT_CACHE_ROOT / "cache_ltx2_conn.pt", map_location="cpu", weights_only=False)
    gen = torch.Generator(device="cpu").manual_seed(42)
    # 768x512x49f -> latent (F=7, H=16, W=24) -> 7*16*24 = 2688 video tokens; audio_num_frames=50
    nf, nh, nw, af = 7, 16, 24, 50
    ltx_v = torch.randn((1, nf * nh * nw, 128), generator=gen, dtype=torch.bfloat16)
    ltx_a = torch.randn((1, af, 128), generator=gen, dtype=torch.bfloat16)
    ltx_t = torch.tensor([0.5], dtype=torch.bfloat16)
    ltx_outs = {}
    ltx_res = {}
    for tag, ckpt in [
        ("v6_H4_Chirp", V6_ROOT / "LTX-2-19B-WarpBit-H4" / "transformer"),
        ("v6_F2_X10", V6_ROOT / "LTX-2-19B-WarpBit-T2.5" / "transformer"),
    ]:
        _cleanup()
        model, info = load_warpbit_dit_into_module(LTX2VideoTransformer3DModel, ckpt, device=device, raw_dtype=torch.bfloat16)
        res_gb = torch.cuda.memory_allocated(device) / 1024**3
        torch.cuda.reset_peak_memory_stats(device)
        kwargs = dict(
            hidden_states=ltx_v.to(device),
            audio_hidden_states=ltx_a.to(device),
            encoder_hidden_states=ltx_emb["vid"][:1].to(device=device, dtype=torch.bfloat16),
            audio_encoder_hidden_states=ltx_emb["aud"][:1].to(device=device, dtype=torch.bfloat16),
            timestep=ltx_t.to(device),
            audio_timestep=ltx_t.to(device),
            num_frames=nf,
            height=nh,
            width=nw,
            audio_num_frames=af,
            return_dict=False,
        )
        _ = model(**kwargs)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        yv, ya = model(**kwargs)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3
        ltx_outs[tag] = (yv.float().cpu(), ya.float().cpu())
        ltx_res[tag] = {
            "mode": info["mode"],
            "resident_gib": round(res_gb, 3),
            "peak_gib": round(peak_gb, 3),
            "single_pass_s": round(dt, 2),
            "finite": bool(torch.isfinite(yv).all().item() and torch.isfinite(ya).all().item()),
        }
        print(f"    [{tag}] Res={res_gb:.2f} GiB | Peak={peak_gb:.2f} GiB | 1-pass={dt:.2f}s", flush=True)
        del model, yv, ya
        _cleanup()
    v_cos = float(F.cosine_similarity(ltx_outs["v6_H4_Chirp"][0].flatten(), ltx_outs["v6_F2_X10"][0].flatten(), dim=0).item())
    a_cos = float(F.cosine_similarity(ltx_outs["v6_H4_Chirp"][1].flatten(), ltx_outs["v6_F2_X10"][1].flatten(), dim=0).item())
    ltx_res["video_velocity_cos_F2_vs_H4"] = round(v_cos, 5)
    ltx_res["audio_velocity_cos_F2_vs_H4"] = round(a_cos, 5)
    print(f"    [LTX-2-19B Velocity Cosine (v6_F2 vs v6_H4)] Video={v_cos:.5f} | Audio={a_cos:.5f}", flush=True)
    out["LTX-2-19B"] = ltx_res
    return out


def main():
    device = torch.device("cuda")
    t_all = time.perf_counter()
    results = {"gpu": torch.cuda.get_device_name(0)}
    results["moe"] = bench_moe_real(device)
    results["qwen_image_2512"] = bench_qwen_image_end2end(device)
    results["video_dits"] = bench_video_dits_steps(device)
    results["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== ALL MoE & DiT OFFICIAL BENCHMARKS COMPLETE ===", flush=True)
    print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
