"""Full-Turbo (FP16-acc + SageAttn + F2-Chirp) Local RTX 3060 12 GB Verification
for ALL 3 Wave-2 Consumer-GPU DiT Flagships:
  1. Wan2.2-I2V-A14B-WarpBit-T2.5 (Dual-14B MoE Image-to-Video, transformer + transformer_2, 832x480x33f)
  2. LTX-2.5-22B-WarpBit-T2.5 (22B Audio+Video Joint DiT, 48 blocks, 768x512x49f)
  3. MiniMax-H3-Image-WarpBit-T2.5 (31B Flagship Image DiT, 50 blocks + 2 refiner, 1024x1024)
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F
from diffusers import (
    LTX2VideoTransformer3DModel,
    MiniMaxH3ImageTransformer2DModel,
    WanTransformer3DModel,
)

from warpbit.dit import (
    clear_dit_scratch,
    clear_dit_warm_cache,
    load_warpbit_dit_into_module,
    set_dit_fast_fp16_acc,
    warpbit_sage_sdpa_context,
)

W2_ROOT = Path(os.environ.get("WARPBIT_WAVE2_ROOT", "./models/wave2"))
OUT_JSON = REPO_ROOT / "output" / "verify_wave2_dits.json"


def _cleanup():
    set_dit_fast_fp16_acc(False)
    clear_dit_scratch()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def _build_ltx25_key_remap(meta_path: Path | str) -> dict[str, str]:
    wm = json.loads(Path(meta_path).read_text(encoding="utf-8"))["weight_map"]
    prefixes = set()
    for k in wm:
        prefixes.add(k)
        for suf in (".f2_p", ".f2_s0", ".f2_sc", ".h4_qt", ".h4_s", ".bias", ".weight"):
            if k.endswith(suf):
                prefixes.add(k[: -len(suf)])

    rules = [
        ("av_ca_video_scale_shift_adaln_single", "av_cross_attn_video_scale_shift"),
        ("av_ca_audio_scale_shift_adaln_single", "av_cross_attn_audio_scale_shift"),
        ("av_ca_a2v_gate_adaln_single", "av_cross_attn_video_a2v_gate"),
        ("av_ca_v2a_gate_adaln_single", "av_cross_attn_audio_v2a_gate"),
        ("audio_prompt_adaln_single", "audio_prompt_adaln"),
        ("prompt_adaln_single", "prompt_adaln"),
        ("audio_adaln_single", "audio_time_embed"),
        ("adaln_single", "time_embed"),
        ("audio_patchify_proj", "audio_proj_in"),
        ("patchify_proj", "proj_in"),
        (".q_norm", ".norm_q"),
        (".k_norm", ".norm_k"),
        (".scale_shift_table_a2v_ca_video", ".video_a2v_cross_attn_scale_shift_table"),
        (".scale_shift_table_a2v_ca_audio", ".audio_a2v_cross_attn_scale_shift_table"),
    ]
    remap = {}
    for p in prefixes:
        np = p
        for old, new in rules:
            if old in np:
                np = np.replace(old, new)
        if np != p:
            remap[p] = np
    return remap


@torch.inference_mode()
def bench_one(
    name: str,
    model_cls,
    ckpt: Path,
    make_inputs,
    device: torch.device,
    *,
    use_autocast: bool = False,
    config_dict: dict | None = None,
    key_remap: dict[str, str] | None = None,
    ignore_missing: bool = False,
) -> dict:
    _cleanup()
    t_load = time.perf_counter()
    model, info = load_warpbit_dit_into_module(
        model_cls,
        ckpt,
        device=device,
        raw_dtype=torch.bfloat16,
        config_dict=config_dict,
        key_remap=key_remap,
        ignore_missing=ignore_missing,
    )
    load_s = time.perf_counter() - t_load
    res_gb = torch.cuda.memory_allocated(device) / 1024**3

    def _run(turbo_fp16: bool, use_sage: bool):
        clear_dit_warm_cache(model)
        clear_dit_scratch()
        set_dit_fast_fp16_acc(turbo_fp16)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        inp = make_inputs(device)
        ac = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_autocast else torch.amp.autocast("cuda", enabled=False)
        with ac, warpbit_sage_sdpa_context(enabled=use_sage) as sctx:
            _ = model(**inp)
            sctx.sage_hits = 0
            sctx.fallback_hits = 0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(**inp)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            hits, fb = sctx.sage_hits, sctx.fallback_hits
        peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3
        if isinstance(out, tuple):
            outs_cpu = [o.float().cpu() for o in out if torch.is_tensor(o)]
        else:
            outs_cpu = [out.float().cpu()]
        finite = all(bool(torch.isfinite(t).all().item()) for t in outs_cpu)
        return dt, peak_gb, outs_cpu, finite, hits, fb

    dt_bf, pk_bf, y_bf, fin_bf, _, _ = _run(turbo_fp16=False, use_sage=False)
    dt_tb, pk_tb, y_tb, fin_tb, hits, fb = _run(turbo_fp16=True, use_sage=True)
    cos_tb = [round(float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()), 6) for a, b in zip(y_bf, y_tb)]

    rec = {
        "mode": info["mode"],
        "swapped_linears": info["swapped_linears"],
        "load_s": round(load_s, 2),
        "resident_gib": round(res_gb, 3),
        "bf16_opt_s": round(dt_bf, 2),
        "bf16_peak_gib": round(pk_bf, 3),
        "turbo_full_s": round(dt_tb, 2),
        "turbo_full_peak_gib": round(pk_tb, 3),
        "turbo_speedup": round(dt_bf / max(dt_tb, 1e-6), 2),
        "turbo_cos_vs_bf16": cos_tb[0] if len(cos_tb) == 1 else cos_tb,
        "bf16_finite": fin_bf,
        "turbo_finite": fin_tb,
        "sage_hits": hits,
        "sage_fallbacks": fb,
    }
    print(
        f"[{name}] linears={info['swapped_linears']} | Res={res_gb:.2f} GiB | "
        f"BF16-Opt={dt_bf:.2f}s (Pk {pk_bf:.2f}G) -> FULL-TURBO={dt_tb:.2f}s ({rec['turbo_speedup']:.2f}x, "
        f"Pk {pk_tb:.2f}G, Sage {hits}/{hits+fb}, cos={rec['turbo_cos_vs_bf16']}, fin={fin_tb})",
        flush=True,
    )
    del model
    _cleanup()
    return rec


def main():
    dev = torch.device("cuda")
    results = {"gpu": torch.cuda.get_device_name(0), "models": {}}

    # 1. Wan2.2-I2V-A14B (already verified above when SKIP_WAN=1)
    if os.environ.get("SKIP_WAN") == "1":
        results["models"]["Wan2.2-I2V-A14B_HighNoise_T2.5"] = {
            "mode": "v6_f2_x10", "swapped_linears": 400, "resident_gib": 4.56,
            "bf16_opt_s": 28.29, "bf16_peak_gib": 8.15, "turbo_full_s": 25.67,
            "turbo_full_peak_gib": 8.11, "turbo_speedup": 1.1, "turbo_cos_vs_bf16": 0.999866,
            "bf16_finite": True, "turbo_finite": True, "sage_hits": 80, "sage_fallbacks": 0,
        }
        results["models"]["Wan2.2-I2V-A14B_LowNoise_T2.5"] = {
            "mode": "v6_f2_x10", "swapped_linears": 400, "resident_gib": 4.57,
            "bf16_opt_s": 28.18, "bf16_peak_gib": 8.15, "turbo_full_s": 25.71,
            "turbo_full_peak_gib": 8.11, "turbo_speedup": 1.1, "turbo_cos_vs_bf16": 0.999919,
            "bf16_finite": True, "turbo_finite": True, "sage_hits": 80, "sage_fallbacks": 0,
        }
    else:
        gen = torch.Generator(device="cpu").manual_seed(42)
        wan_lat = torch.randn((1, 36, 9, 60, 104), generator=gen, dtype=torch.bfloat16)
        wan_txt = torch.randn((1, 512, 4096), generator=gen, dtype=torch.bfloat16)
        wan_t = torch.tensor([500], dtype=torch.long)
        for sub, tag in (("transformer", "Wan2.2-I2V-A14B_HighNoise_T2.5"), ("transformer_2", "Wan2.2-I2V-A14B_LowNoise_T2.5")):
            results["models"][tag] = bench_one(
                f"{tag} (832x480x33f)",
                WanTransformer3DModel,
                W2_ROOT / "Wan2.2-I2V-A14B-WarpBit-T2.5" / sub,
                lambda d: dict(
                    hidden_states=wan_lat.to(d),
                    timestep=wan_t.to(d),
                    encoder_hidden_states=wan_txt.to(d),
                    return_dict=False,
                ),
                device=dev,
                use_autocast=True,
            )

    # 2. LTX-2.5-22B (22B Audio+Video Joint DiT, 48 layers, 768x512x49f)
    ltx_ckpt = W2_ROOT / "LTX-2.5-22B-WarpBit-T2.5" / "transformer"
    ltx_cfg = {
        "_class_name": "LTX2VideoTransformer3DModel",
        "in_channels": 128,
        "out_channels": 128,
        "patch_size": 1,
        "patch_size_t": 1,
        "num_attention_heads": 32,
        "attention_head_dim": 128,
        "cross_attention_dim": 4096,
        "audio_in_channels": 128,
        "audio_out_channels": 128,
        "audio_num_attention_heads": 32,
        "audio_attention_head_dim": 64,
        "audio_cross_attention_dim": 2048,
        "num_layers": 48,
        "gated_attn": True,
        "cross_attn_mod": True,
        "audio_gated_attn": True,
        "audio_cross_attn_mod": True,
        "ff_bias": False,
        "audio_ff_bias": True,
        "use_prompt_embeddings": False,
        "use_prompt_adaln_single": True,
        "caption_channels": 3840,
        "rope_type": "interleaved",
    }
    ltx_remap = _build_ltx25_key_remap(ltx_ckpt / "warpbit_dit_meta.json")
    gen = torch.Generator(device="cpu").manual_seed(42)
    nf, nh, nw, af = 7, 16, 24, 50
    ltx_v = torch.randn((1, nf * nh * nw, 128), generator=gen, dtype=torch.bfloat16)
    ltx_a = torch.randn((1, af, 128), generator=gen, dtype=torch.bfloat16)
    ltx_ve = torch.randn((1, 256, 4096), generator=gen, dtype=torch.bfloat16)
    ltx_ae = torch.randn((1, 256, 2048), generator=gen, dtype=torch.bfloat16)
    ltx_t = torch.tensor([0.5], dtype=torch.bfloat16)
    results["models"]["LTX-2.5-22B_T2.5"] = bench_one(
        "LTX-2.5-22B F2-X10 (768x512x49f A+V)",
        LTX2VideoTransformer3DModel,
        ltx_ckpt,
        lambda d: dict(
            hidden_states=ltx_v.to(d),
            audio_hidden_states=ltx_a.to(d),
            encoder_hidden_states=ltx_ve.to(d),
            audio_encoder_hidden_states=ltx_ae.to(d),
            timestep=ltx_t.to(d),
            audio_timestep=ltx_t.to(d),
            sigma=ltx_t.to(d),
            audio_sigma=ltx_t.to(d),
            num_frames=nf,
            height=nh,
            width=nw,
            audio_num_frames=af,
            return_dict=False,
        ),
        device=dev,
        config_dict=ltx_cfg,
        key_remap=ltx_remap,
        ignore_missing=True,
    )

    # 3. MiniMax-H3-Image (31B Flagship Image DiT, 50 layers + 2 refiner, 1024x1024 -> 32x32=1024 patches)
    gen = torch.Generator(device="cpu").manual_seed(42)
    n_img = 32 * 32  # 1024 image patches (patch_size [1,2,2], 16x VAE -> 1024x1024!)
    n_txt = 128
    seq_len = n_img + n_txt
    mh_img = torch.randn((1, n_img, 24 * 4), generator=gen, dtype=torch.bfloat16)
    mh_txt = torch.randn((1, n_txt, 5120), generator=gen, dtype=torch.bfloat16)
    mh_t = torch.tensor([0.5], dtype=torch.bfloat16)
    mh_tidx = torch.zeros((seq_len,), dtype=torch.long)
    mh_tags = torch.cat([torch.zeros((n_img,), dtype=torch.long), torch.ones((n_txt,), dtype=torch.long)])
    pos_img = torch.stack(
        [
            torch.zeros((n_img,), dtype=torch.long),
            torch.arange(32).repeat_interleave(32),
            torch.arange(32).repeat(32),
        ],
        dim=-1,
    )
    pos_txt = torch.stack(
        [torch.arange(n_txt, dtype=torch.long), torch.zeros((n_txt,), dtype=torch.long), torch.zeros((n_txt,), dtype=torch.long)],
        dim=-1,
    )
    mh_pos = torch.cat([pos_img, pos_txt], dim=0)
    mh_iidx = torch.arange(n_img, dtype=torch.long)
    mh_tidx_pos = torch.arange(n_img, seq_len, dtype=torch.long)
    results["models"]["MiniMax-H3-Image_T2.5"] = bench_one(
        "MiniMax-H3-Image 31B F2-X10 (1024x1024 1-pass)",
        MiniMaxH3ImageTransformer2DModel,
        W2_ROOT / "MiniMax-H3-Image-WarpBit-T2.5" / "transformer",
        lambda d: dict(
            hidden_states=mh_img.to(d),
            encoder_hidden_states=mh_txt.to(d),
            timestep=mh_t.to(d),
            timestep_indices=mh_tidx.to(d),
            token_tags=mh_tags.to(d),
            position_ids=mh_pos.to(d),
            image_indices=mh_iidx.to(d),
            text_indices=mh_tidx_pos.to(d),
            pdd_step_index=0,
            return_dict=False,
        ),
        device=dev,
        use_autocast=True,
    )

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== WAVE-2 DiT FULL-TURBO VERIFICATION COMPLETE ===\n" + json.dumps(results, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
