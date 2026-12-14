"""24 GB Consumer GPU (RTX 4090 sm_89) Full-Turbo Live Benchmark Suite
for ALL 4 Big 24 GB H4-Chirp Flagships (streaming pull -> verify -> delete to keep disk <35 GB):
  1. MiniMax-H3-Image-WarpBit-H4  (16.02 GiB, 33.1B Image DiT, 1024x1024)
  2. FLUX.2-dev-WarpBit-H4        (15.72 GiB, 32.2B MMDiT, 1024x1024)
  3. LTX-2.5-22B-WarpBit-H4       (10.74 GiB, 22B Audio+Video DiT, 768x512x49f)
  4. Wan2.2-I2V-A14B-WarpBit-H4   (14.40 GiB total, Dual-14B I2V MoE, 832x480x33f)

Usage:
  HF_TOKEN=... python3 tests/verify_24gb_h4_suite.py --out /tmp/verify_24gb_h4_rtx4090.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download

from warpbit.dit import (
    clear_dit_scratch,
    clear_dit_warm_cache,
    load_warpbit_dit_into_module,
    set_dit_fast_fp16_acc,
    warpbit_sage_sdpa_context,
)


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
    reps: int = 2,
) -> dict:
    _cleanup()
    t0 = time.perf_counter()
    model, info = load_warpbit_dit_into_module(
        model_cls,
        ckpt,
        device=device,
        raw_dtype=torch.bfloat16,
        config_dict=config_dict,
        key_remap=key_remap,
        ignore_missing=ignore_missing,
    )
    load_s = time.perf_counter() - t0
    res_gib = torch.cuda.memory_allocated(device) / 1024**3
    print(f"  [{name}] loaded in {load_s:.2f}s | resident={res_gib:.3f} GiB | swapped={info.get('swapped_linears')}", flush=True)

    def _run(turbo_fp16: bool, use_sage: bool):
        clear_dit_warm_cache(model)
        clear_dit_scratch()
        set_dit_fast_fp16_acc(turbo_fp16)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        inp = make_inputs(device)
        ac = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_autocast else torch.amp.autocast("cuda", enabled=False)
        with ac, warpbit_sage_sdpa_context(enabled=use_sage) as sctx:
            out = model(**inp)
            torch.cuda.synchronize()
            sctx.sage_hits = 0
            sctx.fallback_hits = 0
            times = []
            for _ in range(reps):
                ts = time.perf_counter()
                out = model(**inp)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - ts)
            sage_hits = sctx.sage_hits // reps
            fb_hits = sctx.fallback_hits // reps
        peak_gib = torch.cuda.max_memory_allocated(device) / 1024**3
        if isinstance(out, (tuple, list)):
            outs_cpu = [o.detach().float().cpu() for o in out if torch.is_tensor(o)]
        else:
            outs_cpu = [out.detach().float().cpu()]
        finite = all(bool(torch.isfinite(t).all().item()) for t in outs_cpu)
        return {
            "latency_s": round(sum(times) / len(times), 4),
            "peak_gib": round(peak_gib, 3),
            "sage_hits": int(sage_hits),
            "fallback_hits": int(fb_hits),
            "finite": finite,
            "outs_cpu": outs_cpu,
        }

    ref = _run(turbo_fp16=False, use_sage=False)
    turbo = _run(turbo_fp16=True, use_sage=True)
    cos_list = [
        round(float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()), 6)
        for a, b in zip(ref["outs_cpu"], turbo["outs_cpu"])
    ]
    speedup = round(ref["latency_s"] / max(1e-6, turbo["latency_s"]), 2)
    meta = json.loads((ckpt / "warpbit_dit_meta.json").read_text(encoding="utf-8"))
    rec = {
        "mode": info.get("mode", meta.get("mode")),
        "swapped_linears": info.get("swapped_linears"),
        "quant_gib": meta.get("total_output_gib"),
        "quantized_ratio_pct": meta.get("quantized_ratio_pct"),
        "weighted_mean_rmse_pct": meta.get("weighted_mean_rmse_pct"),
        "load_s": round(load_s, 2),
        "resident_gib": round(res_gib, 3),
        "bf16_opt_s": ref["latency_s"],
        "bf16_peak_gib": ref["peak_gib"],
        "turbo_full_s": turbo["latency_s"],
        "turbo_full_peak_gib": turbo["peak_gib"],
        "turbo_speedup": speedup,
        "turbo_cos_vs_bf16": cos_list[0] if len(cos_list) == 1 else cos_list,
        "bf16_finite": ref["finite"],
        "turbo_finite": turbo["finite"],
        "sage_hits": turbo["sage_hits"],
        "sage_fallbacks": turbo["fallback_hits"],
    }
    print(f"  [{name}] DONE -> {json.dumps(rec)}", flush=True)
    del model
    _cleanup()
    return rec


def _pull_hf(repo: str, work_dir: Path) -> Path:
    dst = work_dir / repo
    if dst.exists():
        shutil.rmtree(dst)
    t0 = time.perf_counter()
    print(f"\n=== Pulling Jugan1996/{repo} from HuggingFace ===", flush=True)
    snapshot_download(
        repo_id=f"Jugan1996/{repo}",
        local_dir=str(dst),
        token=os.environ.get("HF_TOKEN") or None,
    )
    print(f"  [Pulled in {time.perf_counter() - t0:.1f}s]", flush=True)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/verify_24gb_h4_rtx4090.json")
    ap.add_argument("--work", default="/tmp/wb_24gb_work")
    ap.add_argument("--only", default="", help="Comma-separated subset: minimax,flux2,ltx25,wan22")
    args = ap.parse_args()

    only = {x.strip().lower() for x in args.only.split(",") if x.strip()}
    work_dir = Path(args.work)
    work_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(dev)
    vram_gb = torch.cuda.get_device_properties(dev).total_memory / 1024**3
    print(f"=== 24 GB H4 Suite on {gpu_name} ({vram_gb:.2f} GiB) ===", flush=True)

    results = {"gpu": gpu_name, "vram_gib": round(vram_gb, 2), "models": {}}
    out_path = Path(args.out)

    def _save():
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # 1. FLUX.2-dev-WarpBit-H4 (15.72 GiB, 32.2B MMDiT, 1024x1024)
    if not only or "flux2" in only:
        from diffusers import Flux2Transformer2DModel
        dst = _pull_hf("FLUX.2-dev-WarpBit-H4", work_dir)
        try:
            g = torch.Generator(device="cpu").manual_seed(20261214)
            n_img, txt_len = 64 * 64, 256
            hs = torch.randn((1, n_img, 128), generator=g, dtype=torch.bfloat16)
            ehs = torch.randn((1, txt_len, 15360), generator=g, dtype=torch.bfloat16)
            t_in = torch.tensor([0.5], dtype=torch.bfloat16)
            g_in = torch.tensor([3.5], dtype=torch.bfloat16)
            gh, gw = torch.arange(64), torch.arange(64)
            hh, ww = torch.meshgrid(gh, gw, indexing="ij")
            img_ids = torch.stack([torch.zeros_like(hh), hh, ww, torch.zeros_like(hh)], dim=-1).reshape(1, n_img, 4)
            txt_ids = torch.zeros((1, txt_len, 4), dtype=torch.long)
            txt_ids[0, :, 3] = torch.arange(txt_len, dtype=torch.long)
            results["models"]["FLUX.2-dev-WarpBit-H4"] = bench_one(
                "FLUX.2-dev H4 (1024x1024)",
                Flux2Transformer2DModel,
                dst / "transformer",
                lambda d: dict(
                    hidden_states=hs.to(d),
                    encoder_hidden_states=ehs.to(d),
                    timestep=t_in.to(d),
                    img_ids=img_ids.to(d),
                    txt_ids=txt_ids.to(d),
                    guidance=g_in.to(d),
                    return_dict=False,
                ),
                device=dev,
            )
            _save()
        finally:
            shutil.rmtree(dst, ignore_errors=True)

    # 2. MiniMax-H3-Image-WarpBit-H4 (16.02 GiB, 33.1B Image DiT, 1024x1024)
    if not only or "minimax" in only:
        try:
            from diffusers import MiniMaxH3ImageTransformer2DModel
            dst = _pull_hf("MiniMax-H3-Image-WarpBit-H4", work_dir)
            try:
                gen = torch.Generator(device="cpu").manual_seed(42)
                n_img, n_txt = 32 * 32, 128
                seq_len = n_img + n_txt
                mh_img = torch.randn((1, n_img, 24 * 4), generator=gen, dtype=torch.bfloat16)
                mh_txt = torch.randn((1, n_txt, 5120), generator=gen, dtype=torch.bfloat16)
                mh_t = torch.tensor([0.5], dtype=torch.bfloat16)
                mh_tidx = torch.zeros((seq_len,), dtype=torch.long)
                mh_tags = torch.cat([torch.zeros((n_img,), dtype=torch.long), torch.ones((n_txt,), dtype=torch.long)])
                pos_img = torch.stack([torch.zeros((n_img,), dtype=torch.long), torch.arange(32).repeat_interleave(32), torch.arange(32).repeat(32)], dim=-1)
                pos_txt = torch.stack([torch.arange(n_txt, dtype=torch.long), torch.zeros((n_txt,), dtype=torch.long), torch.zeros((n_txt,), dtype=torch.long)], dim=-1)
                mh_pos = torch.cat([pos_img, pos_txt], dim=0)
                mh_iidx = torch.arange(n_img, dtype=torch.long)
                mh_tidx_pos = torch.arange(n_img, seq_len, dtype=torch.long)
                results["models"]["MiniMax-H3-Image-WarpBit-H4"] = bench_one(
                    "MiniMax-H3-Image H4 (1024x1024)",
                    MiniMaxH3ImageTransformer2DModel,
                    dst / "transformer",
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
                _save()
            finally:
                shutil.rmtree(dst, ignore_errors=True)
        except Exception as exc:
            results["models"]["MiniMax-H3-Image-WarpBit-H4"] = {"error": str(exc)}
            _save()

    # 3. LTX-2.5-22B-WarpBit-H4 (10.74 GiB, 22B Audio+Video DiT, 768x512x49f)
    if not only or "ltx25" in only:
        from diffusers import LTX2VideoTransformer3DModel
        dst = _pull_hf("LTX-2.5-22B-WarpBit-H4", work_dir)
        try:
            ltx_ckpt = dst / "transformer"
            ltx_cfg = {
                "_class_name": "LTX2VideoTransformer3DModel",
                "in_channels": 128, "out_channels": 128, "patch_size": 1, "patch_size_t": 1,
                "num_attention_heads": 32, "attention_head_dim": 128, "cross_attention_dim": 4096,
                "audio_in_channels": 128, "audio_out_channels": 128,
                "audio_num_attention_heads": 32, "audio_attention_head_dim": 64, "audio_cross_attention_dim": 2048,
                "num_layers": 48, "gated_attn": True, "cross_attn_mod": True,
                "audio_gated_attn": True, "audio_cross_attn_mod": True,
                "ff_bias": False, "audio_ff_bias": True,
                "use_prompt_embeddings": False, "use_prompt_adaln_single": True,
                "caption_channels": 3840, "rope_type": "interleaved",
            }
            ltx_remap = _build_ltx25_key_remap(ltx_ckpt / "warpbit_dit_meta.json")
            gen = torch.Generator(device="cpu").manual_seed(42)
            nf, nh, nw, af = 7, 16, 24, 50
            ltx_v = torch.randn((1, nf * nh * nw, 128), generator=gen, dtype=torch.bfloat16)
            ltx_a = torch.randn((1, af, 128), generator=gen, dtype=torch.bfloat16)
            ltx_ve = torch.randn((1, 256, 4096), generator=gen, dtype=torch.bfloat16)
            ltx_ae = torch.randn((1, 256, 2048), generator=gen, dtype=torch.bfloat16)
            ltx_t = torch.tensor([0.5], dtype=torch.bfloat16)
            results["models"]["LTX-2.5-22B-WarpBit-H4"] = bench_one(
                "LTX-2.5-22B H4 (768x512x49f A+V)",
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
                    num_frames=nf, height=nh, width=nw, audio_num_frames=af,
                    return_dict=False,
                ),
                device=dev,
                config_dict=ltx_cfg,
                key_remap=ltx_remap,
                ignore_missing=True,
            )
            _save()
        finally:
            shutil.rmtree(dst, ignore_errors=True)

    # 4. Wan2.2-I2V-A14B-WarpBit-H4 (14.40 GiB total, Dual-14B I2V MoE, 832x480x33f)
    if not only or "wan22" in only:
        from diffusers import WanTransformer3DModel
        dst = _pull_hf("Wan2.2-I2V-A14B-WarpBit-H4", work_dir)
        try:
            gen = torch.Generator(device="cpu").manual_seed(42)
            wan_lat = torch.randn((1, 36, 9, 60, 104), generator=gen, dtype=torch.bfloat16)
            wan_txt = torch.randn((1, 512, 4096), generator=gen, dtype=torch.bfloat16)
            wan_t = torch.tensor([500], dtype=torch.long)
            for sub, tag in (("transformer", "Wan2.2-I2V-A14B_HighNoise_H4"), ("transformer_2", "Wan2.2-I2V-A14B_LowNoise_H4")):
                results["models"][tag] = bench_one(
                    f"{tag} (832x480x33f)",
                    WanTransformer3DModel,
                    dst / sub,
                    lambda d: dict(
                        hidden_states=wan_lat.to(d),
                        timestep=wan_t.to(d),
                        encoder_hidden_states=wan_txt.to(d),
                        return_dict=False,
                    ),
                    device=dev,
                    use_autocast=True,
                )
            _save()
        finally:
            shutil.rmtree(dst, ignore_errors=True)

    print("\n=== ALL 24 GB H4 BENCHMARKS COMPLETE ===\n" + json.dumps(results, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
